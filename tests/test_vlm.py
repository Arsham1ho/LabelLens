import json

from labellens.dataset import load
from labellens.opinions import load_vlm, vlm


def test_vlm_flags_empty_and_wrong_kind(tiny, tmp_path):
    ds = load(tiny)
    ids = sorted(ds.boxes)
    scores = {"boxes": {str(i): {"probs": {"1d": 0.95, "2d": 0.03, "none": 0.02}} for i in ids}}
    scores["boxes"][str(ids[0])]["probs"] = {"1d": 0.05, "2d": 0.05, "none": 0.9}
    scores["boxes"][str(ids[1])]["probs"] = {"1d": 0.02, "2d": 0.08, "none": 0.9}
    # a 1D-labelled box the model sees as a 2D code
    one_d = next(i for i in ids[2:] if ds.classes[ds.boxes[i].cls] in ("ean13", "code128"))
    scores["boxes"][str(one_d)]["probs"] = {"1d": 0.05, "2d": 0.9, "none": 0.05}
    p = tmp_path / "vlm.json"
    p.write_text(json.dumps(scores))

    fs = vlm(ds, load_vlm(p))
    got = {(f.check, f.box_id) for f in fs}
    assert got == {("vlm.no_object", ids[0]), ("vlm.no_object", ids[1]), ("vlm.wrong_kind", one_d)}


def test_vlm_ignores_unsure_scores(tiny, tmp_path):
    ds = load(tiny)
    scores = {"boxes": {str(i): {"probs": {"1d": 0.4, "2d": 0.3, "none": 0.3}} for i in ds.boxes}}
    p = tmp_path / "vlm.json"
    p.write_text(json.dumps(scores))
    assert vlm(ds, load_vlm(p)) == []
