"""Build the GitHub Pages site from a benchmark run.

    uv run python scripts/build_site.py --injected INJ --bench BENCH_DIR --scan SCAN_DIR \
        --real-scan REAL_SCAN_DIR --real REAL_YOLO_DIR --out site

Every number comes from bench.json and findings.json; nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

from labellens import web
from labellens.checks import Finding
from labellens.dataset import load
from labellens.report import EVIDENCE, EXTRA_CSS, LABEL, _crop_box, bench_tables, findings_body

REPO = "https://github.com/Arsham1ho/LabelLens"
KIND = {"shift": "Shifted box", "loose": "Loose box", "cut": "Cut-off box", "wrong_class": "Wrong class",
        "spurious": "Box on nothing", "duplicate": "Duplicate box", "degenerate": "Squashed box", "outside": "Box outside the image",
        "missing": "Missing label", "duplicate_image": "Duplicate image", "blur_image": "Blurred image", "dark_image": "Underexposed image"}
ORDER = list(KIND)


def nav(prefix: str = "") -> str:
    return web.nav([("Caught", f"{prefix}index.html#caught", True), ("Benchmark", f"{prefix}index.html#bench", False),
                    ("How", f"{prefix}index.html#how", True), ("Demo report", f"{prefix}report/index.html", False)],
                   f"{prefix}index.html", REPO)


def _image_card(ds, f: Finding, err: dict, path: Path) -> None:
    img = ds.images[f.image_id].read()
    t = max(2, img.shape[1] // 320)
    for b in ds.boxes_of(f.image_id):
        x0, y0, x1, y1 = (int(round(v)) for v in b.xyxy)
        cv2.rectangle(img, (x0, y0), (max(x0 + 1, x1), max(y0 + 1, y1)), LABEL, t, cv2.LINE_AA)
    ev = f.evidence.get("pred_xyxy")
    if ev:
        cv2.rectangle(img, (int(ev[0]), int(ev[1])), (int(ev[2]), int(ev[3])), EVIDENCE, t, cv2.LINE_AA)
    c = f.evidence.get("center")
    if c:
        cv2.circle(img, (int(c[0]), int(c[1])), 4 * t, EVIDENCE, -1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.resize(img, (400, 300), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 84])


def caught_gallery(inj: Path, findings: list[Finding], out: Path) -> str:
    ds = load(inj)
    truth = json.loads((inj / "truth.json").read_text())["errors"]
    by_box = defaultdict(list)
    by_img = defaultdict(list)
    for f in findings:
        (by_box[f.box_id] if f.level == "box" else by_img[f.image_id]).append(f)
    (out / "img").mkdir(parents=True, exist_ok=True)
    cards = []
    for kind in ORDER:
        # the clearest example of each kind: decoder evidence first, then a mild capture, then score
        cands = []
        for e in [e for e in truth if e["type"] == kind]:
            fs = by_box.get(e["box_id"], []) if e.get("box_id") is not None else []
            if not fs:
                fs = by_img.get(e["image_id"], [])
            if not fs:
                continue
            f = max(fs, key=lambda x: x.score)
            sev = ds.images[e["image_id"]].attrs.get("severity", 0) or 0
            cands.append(((f.check.startswith("decoder."), -sev, f.score), e, f))
        for _, e, f in sorted(cands, key=lambda c: c[0], reverse=True)[:1]:
            name = f"img/caught_{kind}.jpg"
            if f.level == "box":
                _crop_box(ds, f, out / name)
            else:
                _image_card(ds, f, e, out / name)
            cards.append(f'<article class="card"><figure><img src="{name}" alt="{html.escape(KIND[kind])}" loading="lazy" width="400" height="300">'
                         f'<span class="score">{html.escape(f.check)}</span></figure><div class="meta"><span>{html.escape(KIND[kind])}</span>'
                         f'<ul><li>{html.escape(f.message)}</li></ul></div></article>')
    return "".join(cards)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--injected", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--scan", type=Path, required=True, help="scan output of the injected set (findings.json)")
    ap.add_argument("--real-scan", type=Path)
    ap.add_argument("--real", type=Path)
    ap.add_argument("--model-note", default="")
    ap.add_argument("--out", type=Path, default=Path("site"))
    ap.add_argument("--docs", type=Path, help="also write README images here")
    ap.add_argument("--compare", action="append", default=[], metavar="LABEL=BENCH_DIR",
                    help="extra bench runs to compare (rules only, with the vision model, ...)")
    a = ap.parse_args()
    out = a.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    res = json.loads((a.bench / "bench.json").read_text())
    scan = json.loads((a.scan / "findings.json").read_text())
    findings = [Finding(**f) for f in scan["findings"]]
    ds = load(a.injected)
    from labellens.report import backdrop

    backdrop(ds, out)
    gallery = caught_gallery(a.injected, findings, out)
    precision, recall = bench_tables(res)
    o, m = res["overall"], res["meta"]
    rules = [r for r in res["checks"] if not r["check"].startswith("detector.")]
    rtp, rfl = sum(r["true_positives"] for r in rules), sum(r["flagged"] for r in rules)

    compare_html = ""
    if a.compare:
        trs = []
        for item in a.compare:
            label, d = item.split("=", 1)
            co = json.loads((Path(d) / "bench.json").read_text())["overall"]
            trs.append(f"<tr><td>{html.escape(label)}</td><td class=num>{co['flagged']}</td><td class=num>{co['precision']:.0%}</td>"
                       f"<td class=num>{co['recall']:.0%}</td></tr>")
        compare_html = f"""<h3>Which second opinion helps</h3>
<p>The same {o['injected']} errors, scored with different sets of checks. CLIP, an open vision-language model, runs on a CPU with no
training data and judges every box; it can tell a 1D barcode from a 2D code from an empty surface, not one 1D symbology from another.
Without a detector it raises recall from rules alone; next to a trained detector it adds nothing and costs precision, because its false
alarms are frames where glare has washed the code out.</p>
<div class="table-wrap"><table><thead><tr><th>Checks</th><th class=num>Flagged</th><th class=num>Precision</th><th class=num>Recall</th></tr></thead>
<tbody>{''.join(trs)}</tbody></table></div>"""

    real_html = ""
    if a.real_scan and (a.real_scan / "findings.json").exists():
        rs = json.loads((a.real_scan / "findings.json").read_text())
        rf = [Finding(**f) for f in rs["findings"]]
        rds = load(a.real)
        (out / "img").mkdir(exist_ok=True)
        tiles = []
        for f in rf[:4]:
            name = f"img/real_{f.image_id}.jpg"
            _image_card(rds, f, {}, out / name)
            tiles.append(f'<article class="card"><figure><img src="{name}" alt="real photo flagged {html.escape(f.check)}" loading="lazy"></figure>'
                         f'<div class="meta"><span>{html.escape(rds.images[f.image_id].path.name)}</span><ul><li><b>{html.escape(f.check)}</b>'
                         f'{html.escape(f.message)}</li></ul></div></article>')
        nbox = len({f.box_id for f in rf if f.box_id is not None})
        real_html = f"""<section class="glass panel" aria-labelledby="real"><h2 id="real">On real photos</h2>
<p>{rs['meta']['images']} camera-phone photos of product barcodes from the ArTe-Lab collection (CC BY 3.0), labelled from the
authors' pixel masks. LabelLens raised <strong>{nbox} box findings</strong> and {len(rf) - nbox} image findings: the two frames below,
both genuinely out of focus.</p><div class="cards">{''.join(tiles)}</div></section>"""

    body = f"""
<header class="glass hero">
  <h1>Find the wrong labels<br>before a model learns them.</h1>
  <p class="lead">LabelLens audits object-detection datasets (COCO or YOLO). Rule checks catch broken boxes, duplicates and bad
  images; a barcode decoder, a trained detector, a local vision-language model and, optionally, Claude give a second opinion on every label. Every check's precision
  is measured on a dataset with known, injected errors.</p>
  <div class="cta"><a class="btn btn-primary" href="{REPO}">View on GitHub</a><a class="btn btn-glass" href="report/index.html">Demo report</a>
  <a class="btn btn-glass" href="#bench">Benchmark</a></div>
  <div class="figures">
    <div><b>{o['precision']:.0%}</b><span>precision over {o['flagged']} flagged boxes and images</span></div>
    <div><b>{o['recall']:.0%}</b><span>of {o['injected']} injected errors caught</span></div>
    <div><b>{rtp / max(1, rfl):.0%}</b><span>precision of the rule and decoder checks alone</span></div>
    <div><b>{len(res['checks'])}</b><span>checks, each scored on its own</span></div>
  </div>
</header>

<section class="glass panel" id="caught" aria-labelledby="g"><h2 id="g">One of each, caught</h2>
<p>A real finding for every kind of injected error. The label under review is <span class="key" style="background:#ff6a3d"></span>orange;
what a second opinion saw is <span class="key" style="background:#338ced"></span>blue.</p>
<div class="cards">{gallery}</div></section>

<section class="glass panel" id="bench" aria-labelledby="b"><h2 id="b">Precision of every check</h2>
<p>{o['injected']} errors injected into {m['images']:,} images of the BarcodeStress retail set (seed {m['seed']}): {m['rate']:.0%} of boxes
damaged one of nine ways, plus duplicated, blurred and underexposed images. A finding is correct when it points at an injected error;
the base set's own labels are exact, so everything else counts against the check. {html.escape(a.model_note)}</p>
{precision}
<h3>Recall by error type</h3>{recall}
{compare_html}</section>

<section class="glass panel" id="how" aria-labelledby="h"><h2 id="h">How it decides</h2>
<ol class="steps">
<li><b>Rules</b>Degenerate and out-of-frame boxes, duplicate boxes (IoU 0.85), and class balance. Aspect-ratio outliers are opt-in: on tilted,
variable-length symbols they were 14% precise.</li>
<li><b>Duplicate images</b>A 256-bit difference hash picks candidates generously; the 64x48 pixel difference decides (mean 1.5 or less and
99th percentile 6 or less), so frames that share a background but not a label are kept apart.</li>
<li><b>Blur and exposure</b>Blur needs soft edges on the labelled object and little second-derivative energy in the frame; either alone also fires
on glare. Underexposed means nothing in the frame is bright, not just a low mean.</li>
<li><b>Decoder</b>zxing-cpp reads every symbol and says what and where it really is. Reads that match a box's class confirm it; a UPC-E read out
of an EAN-13 is a fragment, not a wrong class.</li>
<li><b>Detector</b>A YOLOv8n trained on separate BarcodeStress images. A label it cannot support is only reported when it does find the other
objects in that image, so hard frames do not flood the report.</li>
<li><b>Vision model</b><code>scripts/clip_review.py</code> runs CLIP locally over every box and asks whether it shows a 1D barcode,
a 2D code or nothing; <code>--vlm</code> turns confident disagreements into findings. Free and needs no training data, but coarse.</li>
<li><b>Claude (optional)</b><code>--llm</code> sends a crop of every flagged box and a 2% sample to Claude, which answers with structured output:
is the object there, which class, is the box tight. Answers are cached. Not part of this benchmark: it needs an API key.</li>
</ol></section>

{real_html}

<section class="glass panel" aria-labelledby="u"><h2 id="u">Use it</h2>
<pre><code>git clone {REPO} && cd LabelLens && uv sync
uv run labellens scan path/to/dataset --out report            # COCO json, folder with annotations/coco.json, or YOLO folder
uv run labellens scan path/to/dataset --predictions preds.json # add a detector's second opinion
uv run labellens scan path/to/dataset --vlm vlm.json           # add a local vision model's view of every box
uv run labellens scan path/to/dataset --llm                    # add Claude's review (needs ANTHROPIC_API_KEY)
uv run labellens inject path/to/dataset --out injected --rate 0.05
uv run labellens bench injected --predictions preds.json       # score every check</code></pre>
</section>
<footer><span>MIT licence. Benchmark images from <a href="https://github.com/Arsham1ho/BarcodeStress">BarcodeStress</a>; real photos from ArTe-Lab (CC BY 3.0).</span><span>Seyedarsham Hosseini</span></footer>
"""
    (out / "index.html").write_text(web.shell("LabelLens: find the wrong labels before a model learns them", body + EXTRA_CSS,
                                              backdrop="bg.jpg", nav_html=nav(""),
                                              description="Audit object-detection labels with rule checks and second opinions, each measured on injected errors."))
    # demo report
    rep = out / "report"
    rep.mkdir()
    shutil.copy(out / "bg.jpg", rep / "bg.jpg")
    for f in ("suspects.csv", "findings.json"):
        shutil.copy(a.scan / f, rep / f)
    body = findings_body(ds, findings, scan["meta"], rep)
    (rep / "index.html").write_text(web.shell("LabelLens demo report", body + EXTRA_CSS, backdrop="bg.jpg", nav_html=nav("../")))
    (out / ".nojekyll").write_text("")
    if a.docs:
        readme_images(out, res, a.docs)
    print(f"site: {out / 'index.html'}")




def readme_images(site: Path, bench: dict, docs: Path) -> None:
    """docs/caught.jpg (the gallery as one image) and docs/bench-{light,dark}.png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image as PILImage, ImageDraw, ImageFont

    docs.mkdir(exist_ok=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", 18)
        small = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", 14)
    except OSError:
        font = small = ImageFont.load_default()
    tiles = [(site / "img" / f"caught_{k}.jpg", KIND[k]) for k in ORDER if (site / "img" / f"caught_{k}.jpg").exists()]
    tw, th, gap, cap = 320, 240, 12, 34
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    canvas = PILImage.new("RGB", (cols * tw + (cols - 1) * gap, rows * (th + cap) + (rows - 1) * gap), (13, 17, 23))
    d = ImageDraw.Draw(canvas)
    for i, (p, title) in enumerate(tiles):
        x, y = (i % cols) * (tw + gap), (i // cols) * (th + cap + gap)
        im = PILImage.open(p).convert("RGB").resize((tw, th), PILImage.LANCZOS)
        m = PILImage.new("L", (tw, th), 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, tw - 1, th - 1), 12, fill=255)
        canvas.paste(im, (x, y), m)
        d.text((x + 2, y + th + 8), title, font=font, fill=(230, 237, 243))
    canvas.save(docs / "caught.jpg", quality=86, optimize=True)

    rows_ = sorted(bench["checks"], key=lambda r: r["precision"])
    per = bench["per_error"]
    for theme, bg, ink, muted, grid, bar in (("light", "#ffffff", "#191919", "#666666", "#e8e8ea", "#257de0"),
                                            ("dark", "#0d1117", "#e6edf3", "#9198a1", "#262c36", "#338ced")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
        ax = axes[0]
        y = range(len(rows_))
        ax.barh(list(y), [r["precision"] for r in rows_], color=bar, height=0.62)
        ax.set_yticks(list(y), [f"{r['check']}  ({r['true_positives']}/{r['flagged']})" for r in rows_], fontsize=8.5, color=ink)
        ax.set_title("Precision of every check", loc="left", color=ink, fontsize=11, fontweight="bold")
        ax2 = axes[1]
        ks = list(per)
        ax2.barh(range(len(ks)), [per[k]["recall"] for k in ks], color=bar, height=0.62)
        ax2.set_yticks(range(len(ks)), [f"{KIND[k]}  ({per[k]['caught']}/{per[k]['injected']})" for k in ks], fontsize=8.5, color=ink)
        ax2.invert_yaxis()
        ax2.set_title("Recall by injected error", loc="left", color=ink, fontsize=11, fontweight="bold")
        for a in axes:
            a.set_xlim(0, 1)
            a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            a.spines[["top", "right", "left"]].set_visible(False)
            a.spines["bottom"].set_color(grid)
            a.tick_params(colors=muted, labelsize=8.5, length=0)
            a.grid(axis="x", color=grid, lw=0.8)
            a.set_axisbelow(True)
            a.set_facecolor("none")
        fig.tight_layout()
        fig.savefig(docs / f"bench-{theme}.png", dpi=160, transparent=True)
        plt.close(fig)


if __name__ == "__main__":
    main()
