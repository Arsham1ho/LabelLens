import json

import cv2
import numpy as np

from labellens import checks, opinions
from labellens.dataset import Box, load, load_yolo, save_coco


def test_clean_dataset_has_no_box_findings(tiny):
    ds = load(tiny)
    fs = checks.geometry(ds) + checks.duplicate_boxes(ds) + opinions.decoder(ds)
    assert fs == []


def test_geometry_flags_degenerate_and_outside(tiny):
    ds = load(tiny)
    ds.boxes[1].y1 = ds.boxes[1].y0 + 1
    ds.boxes[2].x0 += 500
    ds.boxes[2].x1 += 500
    got = {(f.check, f.box_id) for f in checks.geometry(ds)}
    assert ("geometry.degenerate", 1) in got and ("geometry.outside", 2) in got
    assert len(got) == 2


def test_duplicate_box(tiny):
    ds = load(tiny)
    b = ds.boxes[3]
    ds.boxes[999] = Box(999, b.image_id, b.cls, b.x0 + 1, b.y0, b.x1 + 1, b.y1)
    fs = checks.duplicate_boxes(ds)
    assert [(f.check, f.box_id) for f in fs] == [("duplicates.box", 999)]


def test_duplicate_image_needs_pixels_to_match(tiny):
    ds = load(tiny)
    img = cv2.imread(str(ds.images[4].path))
    dup = tiny / "images" / "dup.jpg"
    cv2.imwrite(str(dup), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    from labellens.dataset import Image

    ds.images[100] = Image(100, dup, 640, 480)
    fs = checks.duplicate_images(ds)
    assert [(f.image_id, f.evidence["other"]) for f in fs] == [(100, 4)]


def test_blur_and_dark(tiny):
    ds = load(tiny)
    p5, p6 = ds.images[5].path, ds.images[6].path
    cv2.imwrite(str(p5), cv2.GaussianBlur(cv2.imread(str(p5)), (0, 0), 5))
    cv2.imwrite(str(p6), (cv2.imread(str(p6)) * 0.15).astype(np.uint8))
    got = {(f.check, f.image_id) for f in checks.image_quality(ds)}
    assert got == {("quality.blur", 5), ("quality.dark", 6)}


def test_class_balance_reports_empty_class(tiny):
    fs = checks.class_balance(load(tiny))
    assert [f.check for f in fs] == ["balance.empty_class"]


def test_decoder_wrong_class_and_shift(tiny):
    ds = load(tiny)
    ds.boxes[7].cls = 1  # labelled qr, really an EAN-13
    b = ds.boxes[8]
    shift = b.w * 0.7
    b.x0 += shift
    b.x1 += shift
    got = {(f.check, f.box_id or f.image_id) for f in opinions.decoder(ds)}
    assert ("decoder.wrong_class", 7) in got
    assert any(c.startswith("decoder.box_") for c, i in got if i == 8) or ("decoder.unlabeled", 8) in got


def test_detector_opinion(tiny, tmp_path):
    ds = load(tiny)
    preds = []
    for b in ds.boxes.values():
        preds.append({"image_id": b.image_id, "category_id": 1, "bbox": [b.x0, b.y0, b.w, b.h], "score": 0.9})
    preds.append({"image_id": 9, "category_id": 1, "bbox": [560, 420, 40, 30], "score": 0.8})  # unlabelled object
    b = ds.boxes[10]
    b.x0, b.x1 = b.x0 - b.w * 0.6, b.x1 + b.w * 0.6  # loose box
    ds.boxes[11].cls = 1  # wrong class
    p = tmp_path / "preds.json"
    p.write_text(json.dumps(preds))
    got = {(f.check, f.box_id or f.image_id) for f in opinions.detector(ds, opinions.load_predictions(p))}
    assert got == {("detector.unlabeled", 9), ("detector.box_fit", 10), ("detector.wrong_class", 11)}


def test_yolo_round_trip(tiny, tmp_path):
    ds = load(tiny)
    root = tmp_path / "yolo"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "data.yaml").write_text("names: {0: ean13, 1: qr}\n")
    for im in ds.images.values():
        (root / "images" / im.path.name).write_bytes(im.path.read_bytes())
        lines = [f"{b.cls} {(b.x0 + b.w / 2) / im.width} {(b.y0 + b.h / 2) / im.height} {b.w / im.width} {b.h / im.height}"
                 for b in ds.boxes_of(im.id)]
        (root / "labels" / (im.path.stem + ".txt")).write_text("\n".join(lines))
    y = load_yolo(root)
    assert len(y.images) == 30 and len(y.boxes) == 30 and y.classes == ["ean13", "qr"]
    a, b = ds.boxes[1], [bb for bb in y.boxes.values() if y.images[bb.image_id].path.name == ds.images[1].path.name][0]
    assert np.allclose(a.xyxy, b.xyxy, atol=0.01)


def test_save_coco_round_trip(tiny, tmp_path):
    ds = load(tiny)
    save_coco(ds, tiny / "annotations" / "copy.json")
    ds2 = load(tiny / "annotations" / "copy.json")
    assert len(ds2.boxes) == len(ds.boxes) and ds2.classes == ds.classes
