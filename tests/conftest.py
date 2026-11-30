import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import zxingcpp


def _ean(text="590123412345"):
    from_check = sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(text))
    return text + str((10 - from_check % 10) % 10)


def make_image(path: Path, payload: str | None, rng, size=(640, 480), at=(140, 120), scale=2):
    """A textured frame with one EAN-13 at a known place; returns its box."""
    W, H = size
    img = (rng.random((H, W, 3)) * 60 + 90).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    box = None
    if payload:
        sym = np.asarray(zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.EAN13).to_image(scale=scale, add_quiet_zones=True))
        sym = cv2.resize(sym, (sym.shape[1], sym.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        h, w = sym.shape
        x, y = at
        img[y:y + h, x:x + w] = sym[..., None]
        q = 11 * scale  # quiet zone
        box = [x + q, y, w - 2 * q, h]
    cv2.imwrite(str(path), img)
    return box


@pytest.fixture
def tiny(tmp_path):
    """A 30-image COCO dataset, two classes, every label correct."""
    rng = np.random.default_rng(0)
    (tmp_path / "images").mkdir()
    images, anns = [], []
    for i in range(1, 31):
        name = f"images/{i:03d}.jpg"
        payload = _ean(f"5901234{i:05d}")
        box = make_image(tmp_path / name, payload, rng, at=(60 + (i % 5) * 20, 80 + (i % 3) * 30))
        images.append({"id": i, "file_name": name, "width": 640, "height": 480})
        anns.append({"id": i, "image_id": i, "category_id": 1, "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
    (tmp_path / "annotations").mkdir()
    coco = {"categories": [{"id": 1, "name": "ean13"}, {"id": 2, "name": "qr"}], "images": images, "annotations": anns}
    (tmp_path / "annotations" / "coco.json").write_text(json.dumps(coco))
    return tmp_path
