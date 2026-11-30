"""Ask an open vision-language model (CLIP) what each labelled box holds.

Runs locally on a CPU, needs no API key, and looks at every box, not a sample.
Each box is cropped with a 15% margin and compared with text prompts for a 1D
barcode, a 2D code and an empty surface. Writes one JSON file that
`labellens scan/bench --vlm FILE` turns into findings.

Usage:
  python scripts/clip_review.py DATASET --out vlm.json [--model openai/clip-vit-base-patch32]

DATASET is a COCO json or a folder with annotations/coco.json. Like
predict_yolo.py this needs torch, so on an Intel Mac run it in its own
environment (see the README).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

PROMPTS = {
    "1d": ["a photo of a linear barcode with black vertical bars",
           "a close-up of a product barcode label with stripes and digits"],
    "2d": ["a photo of a QR code, a square pattern of black and white modules",
           "a close-up of a small square two-dimensional matrix code"],
    "none": ["a photo of a plain surface with no barcode",
             "a close-up of wood, fabric, metal or paper texture without any code"],
}
KIND = {"ean13": "1d", "code128": "1d", "upca": "1d", "ean8": "1d", "qr": "2d", "datamatrix": "2d"}


def load_coco(path: Path) -> tuple[dict, Path]:
    p = path / "annotations" / "coco.json" if path.is_dir() else path
    root = p.parent.parent if p.parent.name == "annotations" else p.parent
    return json.loads(p.read_text()), root


def crop(img: np.ndarray, bbox, margin: float = 0.15) -> np.ndarray:
    x, y, w, h = bbox
    H, W = img.shape[:2]
    x0, y0 = int(max(0, x - w * margin)), int(max(0, y - h * margin))
    x1, y1 = int(min(W, x + w * (1 + margin))), int(min(H, y + h * (1 + margin)))
    c = img[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    coco, root = load_coco(a.dataset)
    images = {im["id"]: im for im in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    model = CLIPModel.from_pretrained(a.model).eval()
    proc = CLIPProcessor.from_pretrained(a.model)
    kinds = list(PROMPTS)
    texts = [t for k in kinds for t in PROMPTS[k]]
    with torch.no_grad():
        tf = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True))
        tf = tf / tf.norm(dim=-1, keepdim=True)

    anns = sorted(coco["annotations"], key=lambda a: a["image_id"])
    out, cache = {}, {}
    for i in range(0, len(anns), a.batch):
        chunk = anns[i:i + a.batch]
        pics = []
        for ann in chunk:
            im = images[ann["image_id"]]
            if im["id"] not in cache:
                cache.clear()
                f = root / im["file_name"]
                cache[im["id"]] = cv2.imread(str(f if f.exists() else root / "images" / Path(im["file_name"]).name))
            pics.append(Image.fromarray(crop(cache[im["id"]], ann["bbox"])))
        with torch.no_grad():
            f = model.get_image_features(**proc(images=pics, return_tensors="pt"))
            f = f / f.norm(dim=-1, keepdim=True)
            logits = model.logit_scale.exp() * f @ tf.T
            # a kind's score is the mean of its prompts' logits, then softmax over kinds
            per_kind = torch.stack([logits[:, [j for j, t in enumerate(texts) if t in PROMPTS[k]]].mean(1) for k in kinds], 1)
            probs = per_kind.softmax(1).numpy()
        for ann, p in zip(chunk, probs):
            out[str(ann["id"])] = {"label": cats[ann["category_id"]], "probs": {k: round(float(v), 4) for k, v in zip(kinds, p)}}
        print(f"{min(i + a.batch, len(anns))}/{len(anns)}", end="\r", flush=True)
    a.out.write_text(json.dumps({"model": a.model, "prompts": PROMPTS, "kinds": KIND, "boxes": out}, indent=0))
    print(f"\n{len(out)} boxes -> {a.out}")


if __name__ == "__main__":
    main()
