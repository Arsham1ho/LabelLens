from types import SimpleNamespace

from labellens.dataset import load
from labellens.vision_llm import Review, Reviewer, crop, review_boxes


class FakeMessages:
    def __init__(self, answers):
        self.answers = answers
        self.calls = 0

    def parse(self, **kw):
        assert kw["model"] == "claude-opus-5-5"
        assert kw["output_format"] is Review
        img = kw["messages"][0]["content"][0]
        assert img["type"] == "image" and img["source"]["media_type"] == "image/jpeg"
        self.calls += 1
        return SimpleNamespace(stop_reason="end_turn", parsed_output=self.answers.pop(0))


def test_reviewer_findings_and_cache(tiny, tmp_path):
    ds = load(tiny)
    answers = [Review(contains_object=False, seen_class="none", fit="empty", confidence=0.9),
               Review(contains_object=True, seen_class="qr", fit="tight", confidence=0.8),
               Review(contains_object=True, seen_class="ean13", fit="loose", confidence=0.7),
               Review(contains_object=True, seen_class="ean13", fit="tight", confidence=0.95)]
    fake = SimpleNamespace(messages=FakeMessages(answers))
    r = Reviewer(tmp_path / "cache", client=fake)
    boxes = [ds.boxes[i] for i in (1, 2, 3, 4)]
    fs = review_boxes(ds, boxes, r, workers=1)
    assert [(f.check, f.box_id) for f in fs] == [("llm.no_object", 1), ("llm.wrong_class", 2), ("llm.box_fit", 3)]
    # second pass is served from the cache
    again = review_boxes(ds, boxes, Reviewer(tmp_path / "cache", client=SimpleNamespace(messages=FakeMessages([]))), workers=1)
    assert len(again) == 3


def test_crop_is_jpeg(tiny):
    ds = load(tiny)
    assert crop(ds, ds.boxes[1])[:2] == b"\xff\xd8"


def test_bench_and_scan_accept_llm_options(capsys):
    import pytest as _pt

    from labellens.cli import main

    for cmd in ("scan", "bench"):
        with _pt.raises(SystemExit) as e:
            main([cmd, "--help"])
        assert e.value.code == 0
        assert "--llm-sample" in capsys.readouterr().out
