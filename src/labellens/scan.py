"""Run every check on a dataset."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import checks, opinions
from .checks import Finding
from .dataset import Dataset

RULES = ("geometry", "duplicates", "quality", "balance", "decoder")


def scan(ds: Dataset, predictions: str | Path | None = None, llm: dict | None = None, vlm: str | Path | None = None,
         only: tuple[str, ...] = RULES, log=print) -> tuple[list[Finding], dict]:
    timing = {}
    findings: list[Finding] = []

    def run(name, fn):
        t = time.time()
        fs = fn()
        timing[name] = round(time.time() - t, 2)
        findings.extend(fs)
        log(f"  {name:<11} {len(fs):>5} findings  {timing[name]:>6.1f}s")

    stats = None
    if "geometry" in only:
        run("geometry", lambda: checks.geometry(ds))
    if "duplicates" in only or "quality" in only:
        t = time.time()
        stats = checks.image_stats(ds)
        timing["image_stats"] = round(time.time() - t, 2)
    if "duplicates" in only:
        run("duplicates", lambda: checks.duplicate_boxes(ds) + checks.duplicate_images(ds, thumbs=stats))
    if "quality" in only:
        run("quality", lambda: checks.image_quality(ds, stats))
    if "balance" in only:
        run("balance", lambda: checks.class_balance(ds))
    if "decoder" in only:
        run("decoder", lambda: opinions.decoder(ds))
    if predictions:
        preds = opinions.load_predictions(predictions)
        run("detector", lambda: opinions.detector(ds, preds))
    if vlm:
        scores = opinions.load_vlm(vlm)
        run("vlm", lambda: opinions.vlm(ds, scores))
    if llm:
        from .vision_llm import Reviewer, review_boxes

        flagged = {f.box_id for f in findings if f.box_id is not None}
        rest = [b for b in ds.boxes.values() if b.id not in flagged]
        rng = np.random.default_rng(llm.get("seed", 0))
        sample = list(rng.choice(rest, size=min(len(rest), int(llm.get("sample", 0.02) * len(ds.boxes))), replace=False)) if rest else []
        boxes = [ds.boxes[i] for i in sorted(flagged) if i in ds.boxes][: llm.get("max", 200)] + sample
        reviewer = Reviewer(Path(llm.get("cache", ".labellens-cache")), model=llm.get("model", "claude-opus-5-5"))
        run("llm", lambda: review_boxes(ds, boxes, reviewer))
    findings.sort(key=lambda f: (-f.score, f.check))
    meta = {"images": len(ds.images), "boxes": len(ds.boxes), "classes": ds.classes, "timing_s": timing,
            "checks_run": list(timing)}
    return findings, meta


def save(findings: list[Finding], meta: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "findings.json").write_text(json.dumps({"meta": meta, "findings": [f.to_dict() for f in findings]}, indent=1))
    import csv

    with open(out / "suspects.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["score", "check", "level", "image_id", "box_id", "message"])
        for f in findings:
            w.writerow([f"{f.score:.2f}", f.check, f.level, f.image_id, f.box_id, f.message])
