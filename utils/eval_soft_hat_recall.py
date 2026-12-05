"""Evaluate hat/head/helmet recall on the held-out soft_hat images.

The detector is 2-class (head/helmet). A soft hat is correct when predicted
as head, dangerous when predicted as helmet. GT labels come from the original
labelme JSONs, so hat recall is measured separately from bare-head recall.

Usage:
  .venv/bin/python utils/eval_soft_hat_recall.py \
      --model runs/detect/.../weights/best.pt \
      --out /tmp/opencode/soft_hat_eval.json
"""
from __future__ import annotations

import argparse
import base64
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT = ROOT / "data/helm-softhat-v2/build_report.json"


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def box_of_shape(s):
    xs = [p[0] for p in s["points"]]
    ys = [p[1] for p in s["points"]]
    return [min(xs), min(ys), max(xs), max(ys)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--json-dir", default=str(ROOT / "data/soft_hat"))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--split", default="new_val_stems")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="1")
    ap.add_argument("--out", default="/tmp/opencode/soft_hat_eval.json")
    args = ap.parse_args()

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    stems = report[args.split]
    model = YOLO(args.model)
    names = model.names

    counts = Counter()  # (gt, pred) pred in {head,helmet,hat,miss}
    per_image = {}
    for stem in stems:
        jp = Path(args.json_dir) / f"{stem}.json"
        doc = json.loads(jp.read_text(encoding="utf-8"))
        img = cv2.imdecode(
            np.frombuffer(base64.b64decode(doc["imageData"]), np.uint8),
            cv2.IMREAD_COLOR,
        )
        r = model.predict(img, conf=args.conf, imgsz=args.imgsz, verbose=False, device=args.device)[0]
        preds = [b for b in r.boxes.data.cpu().numpy()]
        used = set()
        rows = []
        for s in doc["shapes"]:
            gt = s["label"]
            gb = box_of_shape(s)
            best_i, best_iou = -1, 0.0
            for i, b in enumerate(preds):
                if i in used:
                    continue
                v = float(iou(gb, b[:4]))
                if v > best_iou:
                    best_i, best_iou = i, v
            if best_i >= 0 and best_iou >= 0.5:
                used.add(best_i)
                pred = names[int(preds[best_i][5])]
                conf = float(preds[best_i][4])
            else:
                pred, conf = "miss", 0.0
            counts[(gt, pred)] += 1
            rows.append({"gt": gt, "pred": pred, "conf": round(conf, 4), "iou": round(best_iou, 4)})
        per_image[stem] = rows

    summary = {}
    for gt in ("hat", "head", "helmet"):
        total = sum(v for (g, _), v in counts.items() if g == gt)
        summary[gt] = {
            "total": total,
            **{p: counts[(gt, p)] for p in ("head", "helmet", "hat", "miss")},
        }
    summary["_conf"] = args.conf
    summary["_model"] = str(args.model)
    summary["_images"] = len(stems)

    print(f"model: {args.model}")
    print(f"val images: {len(stems)}, conf={args.conf}, imgsz={args.imgsz}")
    for gt in ("hat", "head", "helmet"):
        s = summary[gt]
        print(
            f"{gt:6s} total={s['total']:4d}  "
            f"->head={s['head']:4d}  ->helmet={s['helmet']:4d}  "
            f"->hat={s['hat']:4d}  miss={s['miss']:4d}"
        )
    if summary["hat"]["total"]:
        h = summary["hat"]
        print(
            f"hat-as-nonhelmet recall: {h['head'] / h['total']:.3f}  "
            f"hat->helmet: {h['helmet'] / h['total']:.3f}  "
            f"hat miss: {h['miss'] / h['total']:.3f}"
        )

    out = {"summary": summary, "per_image": per_image}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
