"""Rule-based checks. Each returns Findings; a finding's score is how suspicious
it is (0 to 1), so a report can be cut at any threshold."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .dataset import Dataset, iou


@dataclass
class Finding:
    check: str  # e.g. "geometry.outside"
    level: str  # "box", "image" or "dataset"
    image_id: int | None
    box_id: int | None
    score: float
    message: str
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _robust_z(values: np.ndarray) -> np.ndarray:
    med = np.median(values)
    mad = np.median(np.abs(values - med)) * 1.4826
    return (values - med) / (mad if mad > 1e-9 else 1e-9)


# ---------------------------------------------------------------- geometry


def geometry(ds: Dataset, tiny_frac: float = 0.0002, aspect_z: float | None = None) -> list[Finding]:
    """Boxes that cannot be right: degenerate, outside the image, or tiny.
    `aspect_z` (off by default) also flags boxes whose aspect ratio is a robust
    outlier for their class; useful where a class has one shape, noisy where it
    does not (tilted or variable-length barcodes)."""
    out = []
    by_cls: dict[int, list] = {}
    for b in ds.boxes.values():
        im = ds.images[b.image_id]
        if b.w < 2 or b.h < 2:
            out.append(Finding("geometry.degenerate", "box", b.image_id, b.id, 1.0,
                               f"box is {b.w:.1f} x {b.h:.1f} px", {"w": b.w, "h": b.h}))
            continue
        over = max(-b.x0, -b.y0, b.x1 - im.width, b.y1 - im.height)
        if over > 2:
            out.append(Finding("geometry.outside", "box", b.image_id, b.id, min(1.0, 0.6 + over / 100),
                               f"box extends {over:.0f} px outside the {im.width}x{im.height} image", {"over_px": over}))
        if b.w * b.h < tiny_frac * im.width * im.height:
            out.append(Finding("geometry.tiny", "box", b.image_id, b.id, 0.6,
                               f"box covers {b.w * b.h / (im.width * im.height):.4%} of the image", {}))
        by_cls.setdefault(b.cls, []).append(b)
    if aspect_z is None:
        return out
    for cls, bs in by_cls.items():
        if len(bs) < 20:
            continue
        la = np.log(np.array([b.w / b.h for b in bs]))
        z = _robust_z(la)
        for b, zz in zip(bs, z):
            if abs(zz) > aspect_z:
                out.append(Finding("geometry.aspect", "box", b.image_id, b.id, min(1.0, 0.4 + abs(zz) / 20),
                                   f"aspect ratio {b.w / b.h:.2f} is unusual for {ds.classes[cls]} (robust z {zz:.1f})",
                                   {"z": float(zz)}))
    return out


# ---------------------------------------------------------------- duplicates


def duplicate_boxes(ds: Dataset, min_iou: float = 0.85) -> list[Finding]:
    out = []
    for image_id, bs in ds.by_image().items():
        bs = sorted(bs, key=lambda b: b.id)
        for i, a in enumerate(bs):
            for b in bs[i + 1 :]:
                v = iou(a.xyxy, b.xyxy)
                if v >= min_iou:
                    same = a.cls == b.cls
                    msg = (f"duplicates box {a.id} (IoU {v:.2f})" if same
                           else f"overlaps box {a.id} with a different class ({ds.classes[a.cls]} vs {ds.classes[b.cls]}, IoU {v:.2f})")
                    out.append(Finding("duplicates.box", "box", image_id, b.id, 0.9 if same else 0.7, msg,
                                       {"other": a.id, "iou": v}))
    return out


def _dhash(gray: np.ndarray, n: int = 16) -> np.ndarray:
    s = cv2.resize(gray, (n + 1, n), interpolation=cv2.INTER_AREA)
    return (s[:, 1:] > s[:, :-1]).ravel()


def duplicate_images(ds: Dataset, max_bits: int = 32, max_mad: float = 1.5, max_p99: float = 6.0,
                     thumbs: dict | None = None) -> list[Finding]:
    """Near-identical images. A 256-bit difference hash picks candidates generously
    (recompression flips many bits on smooth, low-texture frames), then the mean
    absolute difference of 64x48 thumbnails decides, so frames that only share a
    plain background are not reported."""
    ids = sorted(ds.images)
    thumbs = thumbs if thumbs is not None else image_stats(ds)
    H = np.array([thumbs[i]["hash"] for i in ids], dtype=np.float32)
    dist = H @ (1 - H).T + (1 - H) @ H.T
    out = []
    flagged = set()
    for a, b in zip(*np.nonzero(np.triu(dist <= max_bits, 1))):
        ia, ib = ids[a], ids[b]
        diff = np.abs(thumbs[ia]["small"].astype(np.float32) - thumbs[ib]["small"].astype(np.float32))
        mad, p99 = float(diff.mean()), float(np.percentile(diff, 99))
        # a copy differs a little everywhere; another frame differs a lot somewhere
        # (a different label on the same plain background), which the mean hides
        if mad <= max_mad and p99 <= max_p99 and ib not in flagged:
            flagged.add(ib)
            out.append(Finding("duplicates.image", "image", ib, None, 0.95,
                               f"near-identical to image {ia} (hash distance {int(dist[a, b])}, pixel difference {mad:.1f})",
                               {"other": ia, "bits": int(dist[a, b]), "mad": mad, "p99": p99}))
    return out


# ---------------------------------------------------------------- image quality


def _edge_sharpness(g: np.ndarray) -> float:
    """Steepest gradient per unit of contrast. A focused edge gives about 1 or more
    whatever the brightness; a defocused one far less."""
    gm = np.sqrt(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2)
    return float(np.percentile(gm, 99) / (np.percentile(g, 99) - np.percentile(g, 1) + 1e-6))


def image_stats(ds: Dataset) -> dict[int, dict]:
    by_img = ds.by_image()
    stats = {}
    for i, im in ds.images.items():
        img = im.read()
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(g, cv2.CV_32F)
        gm = np.sqrt(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2)
        box_edge = None
        bs = [b for b in by_img.get(i, []) if b.w >= 8 and b.h >= 8]
        if bs:
            b = max(bs, key=lambda b: b.w * b.h)
            x0, y0, x1, y1 = (int(round(v)) for v in b.xyxy)
            crop = g[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
            if crop.size > 64:
                box_edge = _edge_sharpness(crop)
        g8 = g.astype(np.uint8)
        stats[i] = {"mean": float(g.mean()), "p99": float(np.percentile(g, 99)),
                    "lap_grad": float(lap.var() / (gm.var() + 1e-6)), "box_edge": box_edge,
                    "hash": _dhash(g8), "small": cv2.resize(g8, (64, 48), interpolation=cv2.INTER_AREA)}
    return stats


def image_quality(ds: Dataset, stats: dict | None = None, edge: float = 0.9, lap_grad: float = 0.025,
                  dark_p99: float = 64.0) -> list[Finding]:
    """Blurry and underexposed images.

    Blur needs two signals: the labelled object's edges are soft (steepest gradient
    under 0.9 per unit contrast) and the whole frame has little second-derivative
    energy relative to its edges. Either alone also fires on frames washed out by
    glare, which have no texture rather than no focus.
    Dark means nothing in the frame is bright: the 99th percentile is under 64/255.
    Frames that are dim but still hold a bright label are not underexposed.
    """
    stats = stats if stats is not None else image_stats(ds)
    out = []
    for i, s in sorted(stats.items()):
        soft = s["box_edge"] is not None and s["box_edge"] < edge
        flat = s["lap_grad"] < (lap_grad if s["box_edge"] is not None else lap_grad / 2)
        if flat and (soft or s["box_edge"] is None):
            depth = (edge - (s["box_edge"] or 0)) / edge if s["box_edge"] is not None else 0.3
            out.append(Finding("quality.blur", "image", i, None, float(min(1.0, 0.6 + depth / 2)),
                               f"soft edges: {s['box_edge'] or 0:.2f} per unit contrast on the labelled object, "
                               f"Laplacian to gradient energy {s['lap_grad']:.3f}",
                               {"box_edge": s["box_edge"], "lap_grad": s["lap_grad"]}))
        if s["p99"] < dark_p99:
            out.append(Finding("quality.dark", "image", i, None, float(min(1.0, 0.6 + (dark_p99 - s["p99"]) / 100)),
                               f"underexposed: 99% of pixels are below {s['p99']:.0f}/255 (mean {s['mean']:.0f})",
                               {"p99": s["p99"], "mean": s["mean"]}))
    return out


# ---------------------------------------------------------------- balance


def class_balance(ds: Dataset, ratio: float = 5.0) -> list[Finding]:
    counts = np.bincount([b.cls for b in ds.boxes.values()], minlength=len(ds.classes))
    out = []
    if counts.sum() == 0:
        return out
    share = counts / counts.sum()
    for c, (n, s) in enumerate(zip(counts, share)):
        if n == 0:
            out.append(Finding("balance.empty_class", "dataset", None, None, 0.8, f"class {ds.classes[c]} has no boxes", {}))
        elif counts.max() / n >= ratio:
            out.append(Finding("balance.rare_class", "dataset", None, None, float(min(1.0, 0.4 + (counts.max() / n) / 50)),
                               f"class {ds.classes[c]} has {n} boxes ({s:.1%}), {counts.max() / n:.0f}x fewer than the largest class",
                               {"count": int(n), "share": float(s)}))
    return out
