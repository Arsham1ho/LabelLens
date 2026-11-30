"""Run an ultralytics YOLO model over a COCO dataset; write COCO results json.

    uv run --with ultralytics python scripts/predict_yolo.py best.pt DATASET --out preds.json

DATASET is a COCO json or a folder with annotations/coco.json. Category ids follow
the model's class order (class k -> category_id k + 1), which must match the
dataset's category order.
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO

    ds = Path(a.dataset)
    cj = ds if ds.suffix == ".json" else ds / "annotations" / "coco.json"
    root = cj.parent.parent if cj.parent.name == "annotations" else cj.parent
    coco = json.loads(cj.read_text())
    model = YOLO(a.weights)
    out = []
    ims = coco["images"]
    for k in range(0, len(ims), 32):
        batch = ims[k:k + 32]
        res = model.predict([str(root / im["file_name"]) for im in batch], conf=a.conf, imgsz=a.imgsz,
                            device=a.device, verbose=False)
        for im, r in zip(batch, res):
            for (x0, y0, x1, y1), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                out.append({"image_id": im["id"], "category_id": int(c) + 1, "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(s)})
        print(f"\r{min(k + 32, len(ims))}/{len(ims)}", end="", flush=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"\n{len(out)} predictions -> {a.out}")


if __name__ == "__main__":
    main()
