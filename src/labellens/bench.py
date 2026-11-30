"""Score every check against the injected ground truth."""

from __future__ import annotations

from collections import defaultdict

from .checks import Finding
from .inject import BOX_ERRORS, IMAGE_ERRORS


def _target(f: Finding) -> tuple:
    return ("box", f.box_id) if f.level == "box" else ("image", f.image_id)


# errors that leave an object in the image with no box over it, so a finding
# "unlabelled object in this image" points at them as well as one on the box
UNCOVERS = {"shift", "cut", "missing", "outside", "degenerate"}


def _truth_targets(err: dict) -> set[tuple]:
    """What a correct finding for this error points at."""
    t = {("image", err["image_id"])} if err.get("box_id") is None else {("box", err["box_id"])}
    if err["type"] in UNCOVERS:
        t.add(("image", err["image_id"]))
    return t


def score(findings: list[Finding], truth: dict) -> dict:
    errors = truth["errors"]
    hit_targets: dict[tuple, list[dict]] = defaultdict(list)
    for e in errors:
        for t in _truth_targets(e):
            hit_targets[t].append(e)
    by_check: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        if f.level != "dataset":
            by_check[f.check].append(f)

    rows = []
    for check, fs in sorted(by_check.items()):
        targets = {_target(f) for f in fs}
        tp = sum(1 for t in targets if t in hit_targets)
        caught = defaultdict(int)
        for t in targets:
            for e in hit_targets.get(t, []):
                caught[e["type"]] += 1
        rows.append({"check": check, "flagged": len(targets), "true_positives": tp,
                     "precision": tp / len(targets) if targets else 0.0, "caught": dict(caught)})

    all_targets = {_target(f) for f in findings if f.level != "dataset"}
    per_type = {}
    for kind in BOX_ERRORS + IMAGE_ERRORS:
        es = [e for e in errors if e["type"] == kind]
        if not es:
            continue
        found = sum(1 for e in es if _truth_targets(e) & all_targets)
        per_type[kind] = {"injected": len(es), "caught": found, "recall": found / len(es)}
    tp_all = sum(1 for t in all_targets if t in hit_targets)
    return {
        "checks": rows,
        "per_error": per_type,
        "overall": {"flagged": len(all_targets), "true_positives": tp_all,
                    "precision": tp_all / len(all_targets) if all_targets else 0.0,
                    "injected": len(errors),
                    "recall": sum(1 for e in errors if _truth_targets(e) & all_targets) / len(errors) if errors else 0.0},
    }
