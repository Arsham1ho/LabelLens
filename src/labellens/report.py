"""HTML reports: the scan of a dataset, and the injected-error benchmark."""

from __future__ import annotations

import html
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import web
from .checks import Finding
from .dataset import Dataset

LABEL = (61, 106, 255)  # BGR: the label under review, orange
EVIDENCE = (237, 140, 51)  # BGR: what a second opinion saw, blue

GROUP = {"geometry": "Box geometry", "duplicates": "Duplicates", "quality": "Image quality", "balance": "Class balance",
         "decoder": "Decoder second opinion", "detector": "Detector second opinion", "llm": "Claude review"}


def _nav(prefix: str = "") -> str:
    return web.nav([("Suspects", f"{prefix}index.html#suspects", False), ("Images", f"{prefix}index.html#images", True),
                    ("All findings", f"{prefix}index.html#all", True)], f"{prefix}index.html",
                   "https://github.com/Arsham1ho/LabelLens")


def backdrop(ds: Dataset, out: Path, n: int = 12) -> str:
    ids = sorted(ds.images)[:: max(1, len(ds.images) // n)][:n]
    tiles = []
    for i in ids:
        try:
            tiles.append(cv2.resize(ds.images[i].read(), (480, 360), interpolation=cv2.INTER_AREA))
        except FileNotFoundError:
            continue
    if len(tiles) < 4:
        return ""
    cols = 4
    rows = len(tiles) // cols
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    grid = cv2.GaussianBlur(grid, (0, 0), 7)
    cv2.imwrite(str(out / "bg.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return "bg.jpg"


def _crop_box(ds: Dataset, f: Finding, path: Path) -> None:
    b = ds.boxes.get(f.box_id)
    img = ds.images[f.image_id].read()
    H, W = img.shape[:2]
    if b is None:
        cv2.imwrite(str(path), cv2.resize(img, (400, 300)))
        return
    x0, y0, x1, y1 = b.xyxy
    ev = f.evidence.get("pred_xyxy")
    if ev:
        x0, y0, x1, y1 = min(x0, ev[0]), min(y0, ev[1]), max(x1, ev[2]), max(y1, ev[3])
    # a 4:3 window around the box sized from its longest side, so a squashed or
    # tiny box still shows the object it should cover
    side = max(x1 - x0, (y1 - y0) * 4 / 3, 48) * 1.7
    ccx, ccy = (x0 + x1) / 2, (y0 + y1) / 2
    cx0, cy0 = int(max(0, ccx - side / 2)), int(max(0, ccy - side * 3 / 8))
    cx1, cy1 = int(min(W, ccx + side / 2)), int(min(H, ccy + side * 3 / 8))
    canvas = img.copy()
    t = max(2, int(round(max(W, H) / 400)))
    if ev:
        cv2.rectangle(canvas, (int(ev[0]), int(ev[1])), (int(ev[2]), int(ev[3])), EVIDENCE, t, cv2.LINE_AA)
    c = f.evidence.get("center")
    if c:
        cv2.circle(canvas, (int(c[0]), int(c[1])), 3 * t, EVIDENCE, -1, cv2.LINE_AA)
    bx0, by0, bx1, by1 = (int(round(v)) for v in b.xyxy)
    cv2.rectangle(canvas, (bx0, by0), (max(bx0 + 1, bx1), max(by0 + 1, by1)), LABEL, t, cv2.LINE_AA)
    cx1, cy1 = max(cx0 + 2, cx1), max(cy0 + 2, cy1)
    crop = canvas[cy0:cy1, cx0:cx1]
    s = min(400 / crop.shape[1], 300 / crop.shape[0])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    pad = np.full((300, 400, 3), (24, 22, 20), np.uint8)
    hh, ww = crop.shape[:2]
    pad[(300 - hh) // 2:(300 - hh) // 2 + hh, (400 - ww) // 2:(400 - ww) // 2 + ww] = crop
    cv2.imwrite(str(path), pad, [cv2.IMWRITE_JPEG_QUALITY, 84])


def _thumb(ds: Dataset, image_id: int, path: Path) -> None:
    img = ds.images[image_id].read()
    for b in ds.boxes_of(image_id):
        x0, y0, x1, y1 = (int(round(v)) for v in b.xyxy)
        cv2.rectangle(img, (x0, y0), (max(x0 + 1, x1), max(y0 + 1, y1)), LABEL, max(2, img.shape[1] // 400), cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.resize(img, (400, int(400 * img.shape[0] / img.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 82])


EXTRA_CSS = """<style>
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:var(--s4);margin-top:var(--s4)}
.card{border-radius:var(--r-inner);overflow:hidden;background:rgba(255,255,255,.04);box-shadow:inset 0 0 0 1px rgba(255,255,255,.08);display:flex;flex-direction:column}
.card figure{margin:0;position:relative;aspect-ratio:4/3;background:#141210}
.card img{width:100%;height:100%;object-fit:contain;display:block}
.card .score{position:absolute;top:8px;right:8px;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;color:#fff;
  background:rgba(20,22,28,.55);-webkit-backdrop-filter:blur(12px);backdrop-filter:blur(12px);box-shadow:inset 0 0 0 1px rgba(255,255,255,.15);font-variant-numeric:tabular-nums}
.card .meta{padding:12px 14px 14px}
.card .meta>span{font-size:12px;color:var(--text-3)}
.card ul{list-style:none;padding:0;margin:6px 0 0}.card li{font-size:13px;line-height:1.45;margin:6px 0;color:var(--text-2);max-width:none}
.card li b{display:block;font-size:12px;color:var(--text);font-weight:600}
.summary th.grp{padding-top:18px;color:var(--text);font-size:14px}
td.num{font-variant-numeric:tabular-nums;text-align:right}
table.all td.msg,td.msg{white-space:normal;min-width:280px}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 2px;vertical-align:baseline}
</style>"""


def findings_body(ds: Dataset, findings: list[Finding], meta: dict, out: Path, top: int = 60) -> str:
    (out / "crops").mkdir(parents=True, exist_ok=True)
    by_box: dict[int, list[Finding]] = defaultdict(list)
    by_img: dict[int, list[Finding]] = defaultdict(list)
    for f in findings:
        if f.level == "box" and f.box_id is not None:
            by_box[f.box_id].append(f)
        elif f.level == "image":
            by_img[f.image_id].append(f)
    box_rank = sorted(by_box.items(), key=lambda kv: (-max(x.score for x in kv[1]), -len(kv[1]), kv[0]))
    img_rank = sorted(by_img.items(), key=lambda kv: (-max(x.score for x in kv[1]), kv[0]))

    cards = []
    for bid, fs in box_rank[:top]:
        f = max(fs, key=lambda x: x.score)
        name = f"crops/b{bid}.jpg"
        _crop_box(ds, f, out / name)
        b = ds.boxes.get(bid)
        cls = ds.classes[b.cls] if b else "?"
        lis = "".join(f'<li><b>{html.escape(x.check)}</b>{html.escape(x.message)}</li>' for x in sorted(fs, key=lambda x: -x.score))
        cards.append(f'<article class="card"><figure><img src="{name}" alt="box {bid} with its evidence" loading="lazy" width="400" height="300">'
                     f'<span class="score">{f.score:.2f}</span></figure><div class="meta"><span>box {bid} · image {f.image_id} · {html.escape(cls)}</span>'
                     f'<ul>{lis}</ul></div></article>')
    imgs = []
    for iid, fs in img_rank[:24]:
        name = f"crops/i{iid}.jpg"
        _thumb(ds, iid, out / name)
        lis = "".join(f'<li><b>{html.escape(x.check)}</b>{html.escape(x.message)}</li>' for x in fs)
        imgs.append(f'<article class="card"><figure><img src="{name}" alt="image {iid}" loading="lazy"></figure>'
                    f'<div class="meta"><span>image {iid}</span><ul>{lis}</ul></div></article>')

    counts = Counter(f.check for f in findings)
    groups: dict[str, list] = defaultdict(list)
    for c, n in sorted(counts.items()):
        groups[c.split(".")[0]].append((c, n))
    mx = max(counts.values(), default=1)
    summary = "".join(
        f'<tr><th colspan="2" class="grp">{GROUP.get(g, g)}</th></tr>' + "".join(
            f'<tr><td>{html.escape(c.split(".", 1)[1].replace("_", " "))}</td><td class="num">{n}'
            f'<span class="meter" aria-hidden="true"><i style="width:{n / mx * 100:.0f}%"></i></span></td></tr>' for c, n in items)
        for g, items in groups.items()) or "<tr><td>No findings.</td></tr>"
    dataset_level = "".join(f"<li>{html.escape(f.message)}</li>" for f in findings if f.level == "dataset") or "<li>No dataset-level issues.</li>"
    allrows = "".join(f"<tr><td class=num>{f.score:.2f}</td><td>{html.escape(f.check)}</td><td class=num>{'' if f.image_id is None else f.image_id}</td>"
                      f"<td class=num>{'' if f.box_id is None else f.box_id}</td><td class=msg>{html.escape(f.message)}</td></tr>"
                      for f in findings[:500])
    ran = ", ".join(GROUP.get(c, c) for c in meta.get("checks_run", []) if c != "image_stats")
    n_boxes, n_imgs = len(by_box), len(by_img)
    return f"""
<header class="glass hero">
  <h1>{n_boxes} suspect boxes,<br>{n_imgs} suspect images.</h1>
  <p class="lead">LabelLens scanned {meta['images']:,} images and {meta['boxes']:,} boxes ({html.escape(', '.join(meta['classes']))}).
  Each finding names the check that raised it and why; its score is how suspicious it is, from 0 to 1.</p>
  <div class="figures"><div><b>{meta['images']:,}</b><span>images</span></div><div><b>{meta['boxes']:,}</b><span>boxes</span></div>
  <div><b>{n_boxes}</b><span>boxes flagged ({n_boxes / max(1, meta['boxes']):.1%})</span></div><div><b>{len(findings)}</b><span>findings in total</span></div></div>
  <p class="muted" style="margin-top:24px">Checks run: {html.escape(ran)}. Files: <a href="suspects.csv">suspects.csv</a>, <a href="findings.json">findings.json</a>.</p>
</header>
<section class="glass panel" aria-labelledby="c"><h2 id="c">What was found</h2>
  <div class="cols"><div class="tbl"><table class="summary"><tbody>{summary}</tbody></table></div>
  <div><h3 style="margin-top:0">Dataset level</h3><ul>{dataset_level}</ul>
  <p class="muted">In the crops, the box under review is <span class="key" style="background:#ff6a3d"></span>orange; what a second
  opinion saw (the detector's box, or the point where the decoder read a symbol) is <span class="key" style="background:#338ced"></span>blue.</p></div></div>
</section>
<section class="glass panel" id="suspects" aria-labelledby="s"><h2 id="s">Most suspicious boxes</h2>
  <div class="cards">{''.join(cards) or '<p>No suspect boxes.</p>'}</div></section>
<section class="glass panel" id="images" aria-labelledby="im"><h2 id="im">Suspect images</h2>
  <div class="cards">{''.join(imgs) or '<p>No suspect images.</p>'}</div></section>
<section class="glass panel" id="all" aria-labelledby="a"><h2 id="a">All findings</h2>
  <p class="muted">The first 500 by score; every finding is in <a href="suspects.csv">suspects.csv</a>.</p>
  <div class="tbl"><table class="all"><thead><tr><th>score</th><th>check</th><th>image</th><th>box</th><th>why</th></tr></thead><tbody>{allrows}</tbody></table></div></section>
"""


def write_report(ds: Dataset, findings: list[Finding], meta: dict, out: Path, top: int = 60) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bg = backdrop(ds, out)
    body = findings_body(ds, findings, meta, out, top)
    (out / "index.html").write_text(web.shell("LabelLens report", body + EXTRA_CSS, backdrop=bg or None, nav_html=_nav()))


def bench_tables(res: dict) -> tuple[str, str]:
    rows = "".join(
        f"<tr><td>{html.escape(r['check'])}</td><td class=num>{r['true_positives']} of {r['flagged']}</td><td>{web.meter(r['precision'])}</td>"
        f"<td class=msg>{html.escape(', '.join(f'{k.replace(chr(95), chr(32))} {v}' for k, v in sorted(r['caught'].items())) or '-')}</td></tr>"
        for r in sorted(res["checks"], key=lambda r: (-r["precision"], -r["flagged"])))
    per = "".join(f"<tr><td>{html.escape(k.replace('_', ' '))}</td><td class=num>{v['caught']} of {v['injected']}</td><td>{web.meter(v['recall'])}</td></tr>"
                  for k, v in res["per_error"].items())
    precision = ('<div class="tbl"><table><thead><tr><th>check</th><th>correct</th><th>precision</th><th>errors it caught</th></tr></thead>'
                 f"<tbody>{rows}</tbody></table></div>")
    recall = f'<div class="tbl"><table><thead><tr><th>injected error</th><th>caught</th><th>recall</th></tr></thead><tbody>{per}</tbody></table></div>'
    return precision, recall


def write_bench(res: dict, out: Path) -> None:
    out = Path(out)
    o, m = res["overall"], res["meta"]
    precision, recall = bench_tables(res)
    body = f"""
<header class="glass hero"><h1>{o['precision']:.0%} precision,<br>{o['recall']:.0%} of errors caught.</h1>
<p class="lead">{o['injected']} known errors injected into {m['images']:,} images (seed {m['seed']}). A finding is correct when it
points at an injected error.</p></header>
<section class="glass panel"><h2>Precision of every check</h2>{precision}</section>
<section class="glass panel"><h2>Recall by error type</h2>{recall}</section>"""
    (out / "index.html").write_text(web.shell("LabelLens benchmark", body + EXTRA_CSS, nav_html=""))
