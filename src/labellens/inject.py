"""Inject known label and image errors into a clean dataset, with ground truth.

Box errors (spread evenly over `rate` of the boxes):
  shift        box moved 35-60% of its size in a random direction
  loose        box grown 1.6-2.0x around its centre
  cut          box cut to 45-60% of its width or height, kept at one end
  wrong_class  class changed to another class
  spurious     an extra box of similar size on empty background
  duplicate    a second copy of the box, jittered by up to 3%
  degenerate   box height squashed to under 2 px
  outside      box pushed 15-40% past the image edge
  missing      the label deleted (the object stays in the image)
Image errors (each on `image_rate` of the images):
  duplicate_image  a re-encoded copy of an image added with its labels
  blur_image       Gaussian blur, sigma 4-6
  dark_image       brightness cut to 12-20%
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .dataset import Box, Dataset, Image, iou, save_coco

BOX_ERRORS = ("shift", "loose", "cut", "wrong_class", "spurious", "duplicate", "degenerate", "outside", "missing")
IMAGE_ERRORS = ("duplicate_image", "blur_image", "dark_image")


def _clip(b: Box, W: int, H: int) -> Box:
    b.x0, b.x1 = max(0.0, b.x0), min(float(W), b.x1)
    b.y0, b.y1 = max(0.0, b.y0), min(float(H), b.y1)
    return b


def inject(ds: Dataset, out: Path, rate: float = 0.05, image_rate: float = 0.01, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    new = Dataset(out, list(ds.classes), {}, {})
    for im in ds.images.values():
        dst = out / "images" / f"{im.id:06d}{im.path.suffix.lower()}"
        try:
            os.symlink(im.path.resolve(), dst)
        except OSError:
            shutil.copy(im.path, dst)
        new.images[im.id] = replace(im, path=dst, attrs=copy.deepcopy(im.attrs))
    for b in ds.boxes.values():
        new.boxes[b.id] = replace(b, attrs=copy.deepcopy(b.attrs))

    truth: list[dict] = []
    next_box = max(new.boxes, default=0) + 1
    ids = sorted(new.boxes)
    n_err = int(round(rate * len(ids)))
    chosen = rng.choice(ids, size=min(n_err, len(ids)), replace=False)
    kinds = [BOX_ERRORS[i % len(BOX_ERRORS)] for i in range(len(chosen))]
    rng.shuffle(kinds)
    for bid, kind in zip(chosen, kinds):
        b = new.boxes[int(bid)]
        im = new.images[b.image_id]
        W, H = im.width, im.height
        cx, cy, w, h = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, b.w, b.h
        t = {"type": kind, "image_id": b.image_id, "box_id": b.id}
        if kind == "shift":
            ang = rng.uniform(0, 2 * np.pi)
            f = rng.uniform(0.35, 0.6)
            b.x0 += np.cos(ang) * f * w; b.x1 += np.cos(ang) * f * w
            b.y0 += np.sin(ang) * f * h; b.y1 += np.sin(ang) * f * h
            _clip(b, W, H)
        elif kind == "loose":
            s = rng.uniform(1.6, 2.0)
            b.x0, b.x1 = cx - w * s / 2, cx + w * s / 2
            b.y0, b.y1 = cy - h * s / 2, cy + h * s / 2
            _clip(b, W, H)
        elif kind == "cut":
            k = rng.uniform(0.45, 0.6)
            if w >= h:
                if rng.random() < 0.5:
                    b.x1 = b.x0 + w * k
                else:
                    b.x0 = b.x1 - w * k
            else:
                if rng.random() < 0.5:
                    b.y1 = b.y0 + h * k
                else:
                    b.y0 = b.y1 - h * k
        elif kind == "wrong_class":
            others = [c for c in range(len(new.classes)) if c != b.cls]
            t["was"] = b.cls
            b.cls = int(rng.choice(others)) if others else b.cls
        elif kind == "spurious":
            existing = [o.xyxy for o in new.boxes.values() if o.image_id == b.image_id]
            for _ in range(50):
                x0 = rng.uniform(0, max(1, W - w)); y0 = rng.uniform(0, max(1, H - h))
                cand = (x0, y0, x0 + w, y0 + h)
                if all(iou(cand, e) < 0.02 for e in existing):
                    break
            nb = Box(next_box, b.image_id, b.cls, *cand)
            new.boxes[next_box] = nb
            t["box_id"] = next_box
            next_box += 1
        elif kind == "duplicate":
            j = rng.uniform(-0.03, 0.03, 4) * np.array([w, h, w, h])
            nb = Box(next_box, b.image_id, b.cls, b.x0 + j[0], b.y0 + j[1], b.x1 + j[2], b.y1 + j[3])
            new.boxes[next_box] = nb
            t["box_id"] = next_box
            next_box += 1
        elif kind == "degenerate":
            hh = rng.uniform(0.3, 1.8)
            b.y0, b.y1 = cy - hh / 2, cy + hh / 2
        elif kind == "outside":
            f = rng.uniform(0.15, 0.4)
            edge = int(rng.integers(4))
            if edge == 0:
                d = b.x0 + f * w; b.x0 -= d; b.x1 -= d
            elif edge == 1:
                d = (W - b.x1) + f * w; b.x0 += d; b.x1 += d
            elif edge == 2:
                d = b.y0 + f * h; b.y0 -= d; b.y1 -= d
            else:
                d = (H - b.y1) + f * h; b.y0 += d; b.y1 += d
        elif kind == "missing":
            t["deleted_xyxy"] = list(b.xyxy)
            t["box_id"] = None
            del new.boxes[b.id]
        truth.append(t)

    # image errors on images not already carrying a box error
    used = {t["image_id"] for t in truth}
    pool = [i for i in sorted(new.images) if i not in used]
    n_img = max(1, int(round(image_rate * len(new.images))))
    picks = rng.choice(pool, size=min(len(pool), n_img * len(IMAGE_ERRORS)), replace=False)
    next_img = max(new.images) + 1
    for k, iid in enumerate(picks):
        kind = IMAGE_ERRORS[k % len(IMAGE_ERRORS)]
        im = new.images[int(iid)]
        img = cv2.imread(str(im.path))
        if kind == "duplicate_image":
            dst = out / "images" / f"{next_img:06d}.jpg"
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 90))])
            new.images[next_img] = Image(next_img, dst, im.width, im.height, {"copy_of": im.id})
            for o in [o for o in list(new.boxes.values()) if o.image_id == im.id]:
                new.boxes[next_box] = replace(o, id=next_box, image_id=next_img, attrs={})
                next_box += 1
            truth.append({"type": kind, "image_id": next_img, "box_id": None, "copy_of": im.id})
            next_img += 1
            continue
        if kind == "blur_image":
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(4, 6))
        else:
            img = np.clip(img.astype(np.float32) * rng.uniform(0.12, 0.2), 0, 255).astype(np.uint8)
        dst = out / "images" / f"{im.id:06d}.jpg"
        dst.unlink()
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        truth.append({"type": kind, "image_id": im.id, "box_id": None})

    save_coco(new, out / "annotations" / "coco.json")
    (out / "truth.json").write_text(json.dumps({"seed": seed, "rate": rate, "image_rate": image_rate,
                                                "boxes": len(ds.boxes), "images": len(ds.images), "errors": truth}, indent=1))
    return {"errors": truth}
