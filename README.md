# LabelLens

**Find the wrong labels in an object-detection dataset before a model learns them.**
Rule checks catch broken boxes, duplicates and bad images; a barcode decoder, a trained
detector, a local vision-language model (CLIP) and, optionally, Claude give a second
opinion on every label. The precision of
every check is measured on a dataset with known, injected errors.

[![ci](https://github.com/Arsham1ho/LabelLens/actions/workflows/ci.yml/badge.svg)](https://github.com/Arsham1ho/LabelLens/actions/workflows/ci.yml)
[![pages](https://github.com/Arsham1ho/LabelLens/actions/workflows/pages.yml/badge.svg)](https://arsham1ho.github.io/LabelLens/)
![python](https://img.shields.io/badge/python-3.12-3776ab)
[![licence](https://img.shields.io/badge/licence-MIT-informational)](LICENSE)

**[Live site with the benchmark and a demo report →](https://arsham1ho.github.io/LabelLens/)**

![One of each injected error, caught: shifted, loose and cut-off boxes, wrong class, a box on nothing, duplicates, a squashed box, a box outside the image, a missing label, a duplicate, blurred and underexposed image](docs/caught.jpg)

Orange is the label under review; blue is what a second opinion saw (the detector's box,
or where the decoder read the symbol).

## Quick start

```bash
git clone https://github.com/Arsham1ho/LabelLens && cd LabelLens && uv sync
uv run labellens scan path/to/dataset --out report             # COCO json, a folder with annotations/coco.json, or a YOLO folder
uv run labellens scan path/to/dataset --predictions preds.json  # add a detector's second opinion
uv run labellens scan path/to/dataset --vlm vlm.json            # add a local vision model's view of every box
uv run labellens scan path/to/dataset --llm                     # add Claude's review (needs ANTHROPIC_API_KEY)
```

`scan` writes `report/index.html` (crops of every suspect box with its evidence),
`suspects.csv` and `findings.json`. Every finding names its check, says why, and has
a score from 0 to 1, so a team can review from the top down.

## Benchmark

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench-dark.png">
  <img alt="Precision of every check and recall by injected error" src="docs/bench-light.png">
</picture>

80 errors injected into the 1,000-image [BarcodeStress](https://github.com/Arsham1ho/BarcodeStress)
retail set (seed 1): 5% of boxes damaged one of nine ways, plus duplicated, blurred and
underexposed images. A finding is correct when it points at an injected error. The
base set's labels are exact (they come from the generator's own geometry), so anything
else counts against the check.

| | flagged | precision | recall |
|---|---|---|---|
| rules, decoder and detector (the default) | 93 | **96%** | **99%** of 80 errors |
| rules and decoder only | 58 | **100%** | 66% |
| rules, decoder and CLIP (no trained model) | 84 | 80% | 78% |
| all four | 110 | 81% | 99% |

Every rule and decoder check scored 100% on its own: degenerate and out-of-frame boxes,
duplicate boxes and images, blur, underexposure, and the decoder's wrong-class and
box-position findings. The detector raises recall from 66% to 99% (loose, shifted,
spurious and missing boxes the rules cannot see) at 100% precision, except its class
check: 6 of 10. Three of the four false alarms are QR against Data Matrix at
confidence 0.77 or less; the one confident miss (0.94) calls a Code 128 an EAN-13. The
one error nothing caught is a box cut short on a single side.
The detector is BarcodeStress's YOLOv8n, 30 epochs on 2,550 synthetic images from a
different seed, so none of these images were in its training set. Raw scores: [bench/results.json](bench/results.json).

```bash
uv run labellens inject path/to/dataset --out injected --rate 0.05 --seed 1
uv run labellens bench injected --predictions preds.json --out bench
```

### What the benchmark changed

The first run was 37% precise. Each fix came from looking at the false alarms:

- **Aspect-ratio outliers** were 14% precise: on tilted, variable-length barcodes no
  shape is unusual. Now opt-in (`geometry(aspect_z=...)`).
- **Decoder "wrong class"** was 12% precise: every false alarm was a UPC-E read out of
  an EAN-13, the short-scan misread. A read that matches the box's class now confirms it,
  and UPC-E or EAN-8 inside an EAN-13 box counts as a fragment.
- **Blur** caught 3 of 10 using Laplacian variance, which measures background texture as
  much as focus. It now needs soft edges on the labelled object (steepest gradient per
  unit contrast under 0.9) *and* little second-derivative energy in the frame: 10 of 10,
  no false alarms. Either signal alone also fires on glare-washed frames.
- **Dark** used the mean, which flagged frames that are dim by design. Underexposed now
  means nothing in the frame is bright (99th percentile under 64).
- **Duplicate images** found by hash alone confused frames sharing a background photo.
  The hash now only picks candidates; the pixel difference decides (mean 1.5 or less and
  99th percentile 6 or less): a copy differs a little everywhere, another frame a lot somewhere.

## On real photos

On 150 real camera-phone photos of product barcodes (ArTe-Lab, CC BY 3.0, labelled from
the authors' pixel masks) LabelLens raised no box findings and flagged two images as
blurred; both are out of focus.

## Checks

| check | what it flags |
|---|---|
| `geometry.degenerate`, `geometry.outside`, `geometry.tiny` | boxes under 2 px, past the image edge, or a tiny share of it |
| `duplicates.box` | two boxes on one object (IoU 0.85 or more) |
| `duplicates.image` | near-identical images |
| `quality.blur`, `quality.dark` | out-of-focus and underexposed images |
| `balance.empty_class`, `balance.rare_class` | classes with no boxes or 5x fewer than the largest |
| `decoder.*` | zxing-cpp reads a symbol that disagrees with the label: another class, outside the box, or not labelled at all |
| `detector.*` | a trained detector disagrees: class, box fit, an unlabelled object, or a label it cannot support while it does find the others |
| `vlm.no_object`, `vlm.wrong_kind` | CLIP, run locally on every box, sees no code, or a 2D code under a 1D label (or the reverse) |
| `llm.*` | Claude, shown a crop, sees no object, another class, or a loose, cut or shifted box |

Second opinions only report positive evidence. A symbol the decoder cannot read, or one
the detector misses in a hard frame, says nothing about the label, so neither is reported.

## Vision model on every box

`scripts/clip_review.py` runs CLIP (`openai/clip-vit-base-patch32`), an open
vision-language model, on a CPU over every labelled box and scores whether the crop
shows a 1D barcode, a 2D code or nothing. `--vlm` turns a confident disagreement
(over 0.8) into `vlm.no_object` or `vlm.wrong_kind`. It needs no API key and no
training data, but it cannot tell QR from Data Matrix or EAN-13 from Code 128.

On the benchmark, `vlm.no_object` is 50% precise (11 of 22) and `vlm.wrong_kind` 40%
(4 of 10, catching every 1D-for-2D swap). Most false alarms are glare frames where the
code is washed out to white: labels a person should look at anyway. Without a trained
detector it lifts recall from 66% to 78%; next to the detector it adds nothing.
Scores for the benchmark set: [bench/clip-scores.json](bench/clip-scores.json),
comparison runs in [bench/compare](bench/compare).

```bash
python scripts/clip_review.py path/to/dataset --out vlm.json   # needs torch and transformers
uv run labellens scan path/to/dataset --vlm vlm.json
```

## Claude review

`--llm` sends a crop of every flagged box plus a 2% random sample to Claude
(`claude-opus-5-5`, low effort) and asks for structured output: is the object there,
which class, and how the box fits (tight, loose, cut off, shifted, empty). Answers with
confidence under 0.5 are ignored, and every answer is cached by the crop's hash, so a
re-run costs nothing. It needs an API key, so it is not part of the published benchmark
yet; `tests/test_llm.py` checks the request and the findings against a stub client.
To score it on the injected set like every other check:

```bash
uv run labellens bench injected --predictions preds.json --llm --out bench-llm
```

`--llm-sample 1.0` reviews every box instead of the flagged ones plus 2%.

## Detector predictions

Any detector works if it writes COCO results (`[{image_id, category_id, bbox, score}]`).
For ultralytics YOLO:

```bash
uv run --with ultralytics python scripts/predict_yolo.py best.pt path/to/dataset --out preds.json
```

Use a model that did not train on the images being checked.

## Development

```bash
uv run pytest -q
```

CI runs the tests on every push. `scripts/build_site.py` builds the site and the README
images from a benchmark run.

## Licence

MIT.
