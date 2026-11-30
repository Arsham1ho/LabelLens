"""Load COCO or YOLO detection datasets into one in-memory form."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class Box:
    id: int
    image_id: int
    cls: int
    x0: float
    y0: float
    x1: float
    y1: float
    attrs: dict = field(default_factory=dict)

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return self.x0, self.y0, self.x1, self.y1


@dataclass
class Image:
    id: int
    path: Path
    width: int
    height: int
    attrs: dict = field(default_factory=dict)

    def read(self) -> np.ndarray:
        img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.path)
        return img


@dataclass
class Dataset:
    root: Path
    classes: list[str]
    images: dict[int, Image]
    boxes: dict[int, Box]

    def boxes_of(self, image_id: int) -> list[Box]:
        return [b for b in self.boxes.values() if b.image_id == image_id]

    def by_image(self) -> dict[int, list[Box]]:
        out: dict[int, list[Box]] = {i: [] for i in self.images}
        for b in self.boxes.values():
            out.setdefault(b.image_id, []).append(b)
        return out


def iou(a: tuple, b: tuple) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_coco(path: str | Path, image_root: str | Path | None = None) -> Dataset:
    path = Path(path)
    coco = json.loads(path.read_text())
    root = Path(image_root) if image_root else _guess_root(path, coco)
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    cat_index = {c["id"]: i for i, c in enumerate(cats)}
    images = {im["id"]: Image(im["id"], root / im["file_name"], im["width"], im["height"], im.get("attributes", {}))
              for im in coco["images"]}
    boxes = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        boxes[a["id"]] = Box(a["id"], a["image_id"], cat_index[a["category_id"]], x, y, x + w, y + h, a.get("attributes", {}))
    return Dataset(root, [c["name"] for c in cats], images, boxes)


def _guess_root(path: Path, coco: dict) -> Path:
    first = coco["images"][0]["file_name"] if coco["images"] else ""
    for cand in (path.parent, path.parent.parent, path.parent / "images"):
        if (cand / first).exists():
            return cand
    return path.parent.parent


def load_yolo(root: str | Path) -> Dataset:
    """A folder with images/, labels/ and data.yaml (ultralytics layout)."""
    root = Path(root)
    names = yaml.safe_load((root / "data.yaml").read_text())["names"] if (root / "data.yaml").exists() else {0: "object"}
    classes = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    images, boxes = {}, {}
    files = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in IMAGE_EXT)
    bid = 1
    for i, p in enumerate(files, start=1):
        h, w = _size(p)
        images[i] = Image(i, p, w, h)
        lbl = root / "labels" / (p.stem + ".txt")
        if not lbl.exists():
            continue
        for line in lbl.read_text().split("\n"):
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, bw, bh = int(float(parts[0])), *map(float, parts[1:5])
            boxes[bid] = Box(bid, i, c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
            bid += 1
    return Dataset(root, classes, images, boxes)


def _size(p: Path) -> tuple[int, int]:
    from PIL import Image as PILImage

    with PILImage.open(p) as im:
        return im.height, im.width


def load(path: str | Path) -> Dataset:
    """A COCO json file, a folder containing annotations/coco.json, or a YOLO folder."""
    path = Path(path)
    if path.suffix == ".json":
        return load_coco(path)
    if (path / "annotations" / "coco.json").exists():
        return load_coco(path / "annotations" / "coco.json", path)
    if (path / "labels").is_dir():
        return load_yolo(path)
    raise ValueError(f"{path}: not a COCO json, a folder with annotations/coco.json, or a YOLO folder")


def save_coco(ds: Dataset, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    coco = {
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(ds.classes)],
        "images": [{"id": im.id, "file_name": str(im.path.relative_to(ds.root)) if im.path.is_relative_to(ds.root) else str(im.path),
                    "width": im.width, "height": im.height, "attributes": im.attrs} for im in ds.images.values()],
        "annotations": [{"id": b.id, "image_id": b.image_id, "category_id": b.cls + 1,
                         "bbox": [round(b.x0, 2), round(b.y0, 2), round(b.w, 2), round(b.h, 2)],
                         "area": round(max(0, b.w) * max(0, b.h), 2), "iscrowd": 0, "attributes": b.attrs}
                        for b in ds.boxes.values()],
    }
    out.write_text(json.dumps(coco))
