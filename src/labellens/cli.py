"""labellens command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def _llm_opts(a) -> dict | None:
    if not a.llm:
        return None
    return {"sample": a.llm_sample, "max": a.llm_max, "model": a.llm_model, "cache": str(Path(a.out) / "llm-cache")}


def _add_llm_args(p) -> None:
    p.add_argument("--vlm", help="vision-model scores for every box, from scripts/clip_review.py")
    p.add_argument("--llm", action="store_true", help="also ask Claude to review flagged boxes and a sample")
    p.add_argument("--llm-sample", type=float, default=0.02, help="share of all boxes Claude also reviews at random")
    p.add_argument("--llm-max", type=int, default=200, help="most boxes sent to Claude in one run")
    p.add_argument("--llm-model", default="claude-opus-5-5")


def cmd_scan(a) -> int:
    from .dataset import load
    from .report import write_report
    from .scan import save, scan

    ds = load(a.dataset)
    _log(f"{len(ds.images)} images, {len(ds.boxes)} boxes, classes {ds.classes}")
    findings, meta = scan(ds, predictions=a.predictions, vlm=a.vlm, llm=_llm_opts(a), log=_log)
    out = Path(a.out)
    save(findings, meta, out)
    write_report(ds, findings, meta, out)
    boxes = len({f.box_id for f in findings if f.box_id is not None})
    imgs = len({f.image_id for f in findings if f.level == "image"})
    print(f"{len(findings)} findings: {boxes} suspect boxes, {imgs} suspect images -> {out / 'index.html'}")
    return 0


def cmd_inject(a) -> int:
    from .dataset import load
    from .inject import inject

    res = inject(load(a.dataset), Path(a.out), rate=a.rate, image_rate=a.image_rate, seed=a.seed)
    from collections import Counter

    print(json.dumps(Counter(e["type"] for e in res["errors"])))
    return 0


def cmd_bench(a) -> int:
    from .bench import score
    from .dataset import load
    from .report import write_bench
    from .scan import scan

    ds = load(a.injected)
    truth = json.loads((Path(a.injected) / "truth.json").read_text())
    findings, meta = scan(ds, predictions=a.predictions, vlm=a.vlm, llm=_llm_opts(a), log=_log)
    res = score(findings, truth)
    res["meta"] = {**meta, "seed": truth["seed"], "rate": truth["rate"], "image_rate": truth["image_rate"]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(res, indent=1))
    write_bench(res, out)
    o = res["overall"]
    print(f"precision {o['precision']:.1%} ({o['true_positives']}/{o['flagged']}), recall {o['recall']:.1%} of {o['injected']} injected errors")
    for r in res["checks"]:
        print(f"  {r['check']:<22} precision {r['precision']:6.1%}  ({r['true_positives']}/{r['flagged']})")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="labellens", description="Find wrong labels in object-detection datasets.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="run every check and write a report")
    s.add_argument("dataset", help="COCO json, a folder with annotations/coco.json, or a YOLO folder")
    s.add_argument("--out", default="labellens-report")
    s.add_argument("--predictions", help="detector predictions, COCO results json")
    _add_llm_args(s)
    s.set_defaults(fn=cmd_scan)

    i = sub.add_parser("inject", help="copy a dataset with known label errors injected")
    i.add_argument("dataset")
    i.add_argument("--out", required=True)
    i.add_argument("--rate", type=float, default=0.05)
    i.add_argument("--image-rate", type=float, default=0.01)
    i.add_argument("--seed", type=int, default=0)
    i.set_defaults(fn=cmd_inject)

    b = sub.add_parser("bench", help="scan an injected dataset and score every check")
    b.add_argument("injected")
    b.add_argument("--out", default="labellens-bench")
    b.add_argument("--predictions")
    _add_llm_args(b)
    b.set_defaults(fn=cmd_bench)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
