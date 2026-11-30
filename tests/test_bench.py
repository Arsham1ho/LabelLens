import json

from labellens.bench import score
from labellens.checks import Finding
from labellens.dataset import load
from labellens.inject import BOX_ERRORS, inject
from labellens.scan import scan


def test_inject_is_reproducible_and_complete(tiny, tmp_path):
    ds = load(tiny)
    a = inject(ds, tmp_path / "a", rate=0.6, image_rate=0.04, seed=3)["errors"]
    b = inject(load(tiny), tmp_path / "b", rate=0.6, image_rate=0.04, seed=3)["errors"]
    assert a == b
    kinds = {e["type"] for e in a}
    assert set(BOX_ERRORS) <= kinds
    truth = json.loads((tmp_path / "a" / "truth.json").read_text())
    assert truth["errors"] == a


def test_score_math():
    truth = {"errors": [{"type": "shift", "image_id": 1, "box_id": 10}, {"type": "missing", "image_id": 2, "box_id": None},
                        {"type": "dark_image", "image_id": 3, "box_id": None}]}
    fs = [Finding("x.a", "box", 1, 10, 1, ""), Finding("x.a", "box", 4, 40, 1, ""),
          Finding("x.b", "image", 2, None, 1, ""), Finding("x.b", "image", 1, None, 1, "")]
    r = score(fs, truth)
    by = {c["check"]: c for c in r["checks"]}
    assert by["x.a"]["precision"] == 0.5
    assert by["x.b"]["precision"] == 1.0  # image 1 holds a shifted box: its object is unlabelled there
    assert r["per_error"]["shift"]["recall"] == 1.0 and r["per_error"]["dark_image"]["recall"] == 0.0
    assert abs(r["overall"]["recall"] - 2 / 3) < 1e-9


def test_end_to_end_bench_on_injected_tiny(tiny, tmp_path):
    inject(load(tiny), tmp_path / "inj", rate=0.6, image_rate=0.04, seed=1)
    ds = load(tmp_path / "inj")
    fs, _ = scan(ds, log=lambda *_: None)
    r = score(fs, json.loads((tmp_path / "inj" / "truth.json").read_text()))
    for kind in ("duplicate", "degenerate", "outside"):
        assert r["per_error"][kind]["recall"] == 1.0, kind
    for c in r["checks"]:
        if c["check"].startswith(("geometry.", "duplicates.")):
            assert c["precision"] == 1.0, c
