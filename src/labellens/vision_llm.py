"""Optional review of label crops by Claude.

Each box is cropped with a margin and Claude answers a fixed set of questions
as structured output. Answers are cached on disk by the crop's hash, so a re-run
costs nothing. Runs only when credentials are available (ANTHROPIC_API_KEY, or an
`ant auth login` profile, which the SDK reads by itself).
"""

from __future__ import annotations

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
from pydantic import BaseModel, Field

from .checks import Finding
from .dataset import Box, Dataset

MODEL = "claude-opus-5-5"

SYSTEM = """You review object-detection labels. You see one crop from a photo: the labelled box plus a 15% margin on every side.
Judge only what is visible. Answer for the object the box is meant to hold:
- contains_object: is there an object of the labelled kind inside the crop?
- seen_class: the kind of object you see (for barcodes: ean13, code128, qr, datamatrix, other_barcode, none).
- fit: how the labelled box (the crop minus its margin) fits the object: tight, loose (much empty space around it),
  cut_off (part of the object is outside), shifted (box is off to one side), empty (no object), or unsure.
- confidence: 0 to 1, how sure you are of the whole answer. Low light, glare or blur that hide the object should lower it."""


class Review(BaseModel):
    contains_object: bool
    seen_class: str
    fit: Literal["tight", "loose", "cut_off", "shifted", "empty", "unsure"]
    confidence: float = Field(ge=0, le=1)


def crop(ds: Dataset, b: Box, margin: float = 0.15, max_side: int = 512) -> bytes:
    img = ds.images[b.image_id].read()
    H, W = img.shape[:2]
    mx, my = b.w * margin, b.h * margin
    x0, y0 = int(max(0, b.x0 - mx)), int(max(0, b.y0 - my))
    x1, y1 = int(min(W, b.x1 + mx)), int(min(H, b.y1 + my))
    c = img[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
    s = max_side / max(c.shape[:2])
    if s < 1:
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


class Reviewer:
    def __init__(self, cache_dir: Path, model: str = MODEL, client=None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def review(self, jpeg: bytes, cls_name: str) -> Review | None:
        key = hashlib.sha256(jpeg + cls_name.encode() + self.model.encode()).hexdigest()[:32]
        cached = self.cache_dir / f"{key}.json"
        if cached.exists():
            return Review.model_validate_json(cached.read_text())
        import anthropic

        try:
            resp = self.client.messages.parse(
                model=self.model,
                max_tokens=2048,
                output_config={"effort": "low"},
                system=SYSTEM,
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(jpeg).decode()}},
                    {"type": "text", "text": f"Labelled class: {cls_name}"},
                ]}],
                output_format=Review,
            )
        except anthropic.RateLimitError:
            return None
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                return None
            raise
        except anthropic.APIConnectionError:
            return None
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return None
        cached.write_text(resp.parsed_output.model_dump_json())
        return resp.parsed_output


def review_boxes(ds: Dataset, boxes: list[Box], reviewer: Reviewer, workers: int = 4) -> list[Finding]:
    def one(b: Box):
        return b, reviewer.review(crop(ds, b), ds.classes[b.cls])

    out = []
    with ThreadPoolExecutor(workers) as ex:
        for b, r in ex.map(one, boxes):
            if r is None or r.confidence < 0.5:
                continue
            cls = ds.classes[b.cls]
            if not r.contains_object or r.fit == "empty":
                out.append(Finding("llm.no_object", "box", b.image_id, b.id, 0.5 + r.confidence / 2,
                                   f"Claude sees no {cls} in this box", json.loads(r.model_dump_json())))
            elif r.seen_class not in ("unsure", "other_barcode") and r.seen_class.lower().replace("-", "") != cls.lower().replace("-", ""):
                out.append(Finding("llm.wrong_class", "box", b.image_id, b.id, 0.4 + r.confidence / 2,
                                   f"labelled {cls}, Claude sees {r.seen_class}", json.loads(r.model_dump_json())))
            elif r.fit in ("loose", "cut_off", "shifted"):
                out.append(Finding("llm.box_fit", "box", b.image_id, b.id, 0.3 + r.confidence / 2,
                                   f"Claude says the box is {r.fit.replace('_', ' ')}", json.loads(r.model_dump_json())))
    return out
