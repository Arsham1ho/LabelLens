"""Second opinions on every label: a barcode decoder and a trained detector.

Both only report positive evidence. A symbol the decoder cannot read, or one the
detector misses in a hard image, says nothing about the label, so neither is
reported; that keeps precision high on datasets full of hard images.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zxingcpp

from .checks import Finding
from .dataset import Dataset, iou

# decoder format -> class names it may be labelled as
ALIASES = {
    "EAN-13": {"ean13", "ean-13", "ean", "upca", "upc-a", "barcode"},
    "UPC-A": {"ean13", "ean-13", "upca", "upc-a", "barcode"},
    "Code 128": {"code128", "code-128", "barcode"},
    "QR Code": {"qr", "qrcode", "qr-code", "barcode"},
    "Data Matrix": {"datamatrix", "data-matrix", "dm", "barcode"},
}
LINEAR = {"EAN-13", "UPC-A", "Code 128", "EAN-8", "UPC-E", "Code 39", "ITF"}
# short symbologies a decoder can read out of part of a longer one (a short-scan misread)
PARTIAL = {"UPC-E", "EAN-8"}


def _norm(name: str) -> str:
    return name.lower().replace(" ", "").replace("_", "")


def _class_matches(fmt: str, cls_name: str) -> bool | None:
    """True or False when the decoded format can be compared with the class name,
    None when the class name is not a symbology this module knows."""
    known = set().union(*ALIASES.values())
    if _norm(cls_name) not in {_norm(k) for k in known}:
        return None
    return _norm(cls_name) in {_norm(k) for k in ALIASES.get(fmt, set())}


def _inside(pt, box, grow=0.1) -> bool:
    x0, y0, x1, y1 = box
    gx, gy = (x1 - x0) * grow, (y1 - y0) * grow
    return x0 - gx <= pt[0] <= x1 + gx and y0 - gy <= pt[1] <= y1 + gy


def decoder(ds: Dataset) -> list[Finding]:
    """zxing-cpp reads every image. A decoded symbol tells us what is really there
    and where: compare it with the labels."""
    out = []
    for image_id, bs in ds.by_image().items():
        img = ds.images[image_id].read()
        try:
            found = zxingcpp.read_barcodes(img)
        except Exception:
            continue
        # boxes that already have a decode matching their class: other reads inside
        # them (fragments, misreads) are not evidence against the label
        confirmed = set()
        for r in found:
            p = r.position
            c = np.mean([[q.x, q.y] for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)], axis=0)
            for b in bs:
                if _inside(c, b.xyxy, 0.0) and _class_matches(str(r.format), ds.classes[b.cls]):
                    confirmed.add(b.id)
        for r in found:
            fmt = str(r.format)
            p = r.position
            pts = np.array([[q.x, q.y] for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)], float)
            c = pts.mean(0)
            dbox = (*pts.min(0), *pts.max(0))
            owners = [b for b in bs if _inside(c, b.xyxy, 0.0)]
            if not owners and fmt in PARTIAL:
                continue  # fragments are too unreliable to report an unlabelled object
            if not owners:
                near = max(bs, key=lambda b: iou(b.xyxy, dbox), default=None)
                if near is not None and _inside(c, near.xyxy, 0.6):
                    out.append(Finding("decoder.box_shifted", "box", image_id, near.id, 0.8,
                                       f"a {fmt} decodes just outside this box; the box is probably shifted or cut short",
                                       {"decoded": r.text, "format": fmt, "center": c.tolist()}))
                else:
                    out.append(Finding("decoder.unlabeled", "image", image_id, None, 0.9,
                                       f"a {fmt} ({r.text[:24]}) decodes at ({c[0]:.0f}, {c[1]:.0f}) where nothing is labelled",
                                       {"decoded": r.text, "format": fmt, "center": c.tolist()}))
                continue
            b = min(owners, key=lambda o: o.w * o.h)
            match = _class_matches(fmt, ds.classes[b.cls])
            if fmt in PARTIAL and _norm(ds.classes[b.cls]) in ("ean13", "upca"):
                continue  # a fragment of the labelled symbol, not a different one
            if match is False and b.id not in confirmed:
                out.append(Finding("decoder.wrong_class", "box", image_id, b.id, 0.9,
                                   f"labelled {ds.classes[b.cls]} but decodes as {fmt}", {"decoded": r.text, "format": fmt}))
            if fmt in LINEAR:
                # the decoder's scan line must lie inside the box end to end
                ends_in = all(_inside(pt, b.xyxy, 0.08) for pt in pts)
                if not ends_in:
                    out.append(Finding("decoder.box_cut", "box", image_id, b.id, 0.7,
                                       "the decoded symbol runs past the box edge; the box is cut short or shifted", {"format": fmt}))
            else:
                v = iou(b.xyxy, dbox)
                if v < 0.5:
                    out.append(Finding("decoder.box_fit", "box", image_id, b.id, float(0.5 + (0.5 - v)),
                                       f"box overlaps the decoded {fmt} with IoU {v:.2f}", {"iou": v, "format": fmt}))
    return out


def load_predictions(path: str | Path) -> dict[int, list[dict]]:
    """COCO results format: [{image_id, category_id, bbox: [x, y, w, h], score}]."""
    preds: dict[int, list[dict]] = {}
    for p in json.loads(Path(path).read_text()):
        x, y, w, h = p["bbox"]
        preds.setdefault(int(p["image_id"]), []).append(
            {"cls": int(p["category_id"]) - 1, "xyxy": (x, y, x + w, y + h), "score": float(p["score"])})
    return preds


def detector(ds: Dataset, preds: dict[int, list[dict]], conf: float = 0.5) -> list[Finding]:
    """Compare labels with a trained detector's predictions."""
    out = []
    for image_id, bs in ds.by_image().items():
        ps = preds.get(image_id, [])
        strong = [p for p in ps if p["score"] >= conf]
        matched_gt = set()
        for b in bs:
            best = max(ps, key=lambda p: iou(b.xyxy, p["xyxy"]), default=None)
            v = iou(b.xyxy, best["xyxy"]) if best else 0.0
            if best and v >= 0.5:
                matched_gt.add(b.id)
                if best["score"] >= conf and best["cls"] != b.cls:
                    out.append(Finding("detector.wrong_class", "box", image_id, b.id, float(0.5 + best["score"] / 2),
                                       f"labelled {ds.classes[b.cls]}, detector says {ds.classes[best['cls']]} ({best['score']:.2f})",
                                       {"pred": ds.classes[best["cls"]], "score": best["score"], "iou": v}))
            elif best and best["score"] >= conf and v >= 0.1:
                matched_gt.add(b.id)
                out.append(Finding("detector.box_fit", "box", image_id, b.id, float(0.5 + (0.5 - v)),
                                   f"the detector's box ({best['score']:.2f}) overlaps this one with IoU {v:.2f}: loose, cut or shifted",
                                   {"iou": v, "score": best["score"], "pred_xyxy": best["xyxy"]}))
        # a label nothing supports, in an image where the detector does find the other objects
        if matched_gt:
            for b in bs:
                if b.id in matched_gt:
                    continue
                v = max((iou(b.xyxy, p["xyxy"]) for p in ps), default=0.0)
                if v < 0.1:
                    out.append(Finding("detector.unsupported", "box", image_id, b.id, 0.75,
                                       "the detector finds the other objects in this image but nothing here", {"best_iou": v}))
        for p in strong:
            if max((iou(p["xyxy"], b.xyxy) for b in bs), default=0.0) < 0.1:
                out.append(Finding("detector.unlabeled", "image", image_id, None, float(p["score"]),
                                   f"the detector finds a {ds.classes[p['cls']]} ({p['score']:.2f}) with no label",
                                   {"pred_xyxy": p["xyxy"], "score": p["score"]}))
    return out


# ---------------------------------------------------------------- vision-language model


KIND = {"ean13": "1d", "code128": "1d", "upca": "1d", "upce": "1d", "ean8": "1d", "code39": "1d",
        "qr": "2d", "datamatrix": "2d", "aztec": "2d", "pdf417": "2d"}


def load_vlm(path: str | Path) -> dict:
    """Scores written by scripts/clip_review.py: per box id, the probability that the
    crop shows a 1D barcode, a 2D code or nothing."""
    data = json.loads(Path(path).read_text())
    return {int(k): v for k, v in data["boxes"].items()}


def vlm(ds: Dataset, scores: dict, threshold: float = 0.8) -> list[Finding]:
    """An open vision-language model (CLIP) looks at every box.

    It can tell a 1D barcode from a 2D code from an empty surface, not QR from
    Data Matrix or EAN-13 from Code 128, so it only judges the kind of code."""
    out = []
    for b in ds.boxes.values():
        s = scores.get(b.id)
        kind = KIND.get(_norm(ds.classes[b.cls]).replace("-", ""))
        if s is None or kind is None:
            continue
        p = s["probs"]
        other = "2d" if kind == "1d" else "1d"
        if p["none"] > threshold:
            out.append(Finding("vlm.no_object", "box", b.image_id, b.id, 0.3 + p["none"] / 2,
                               f"the vision model sees no code in this box ({p['none']:.0%} sure)", {"probs": p}))
        elif p[other] > threshold:
            out.append(Finding("vlm.wrong_kind", "box", b.image_id, b.id, 0.3 + p[other] / 2,
                               f"labelled {ds.classes[b.cls]} ({kind.upper()}), the vision model sees a {other.upper()} code ({p[other]:.0%} sure)",
                               {"probs": p}))
    return out
