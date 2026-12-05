"""Run the helmet model on VideoInspector no-helmet frames.

The frames already have a green person box and a red head box drawn by the
deployment probe. We extract the green person boxes, remove both overlays from
the full frame, run the detector (full-frame, like deployment), and associate
detections to each person box. All inputs are expected to be no-helmet.

Usage:
  .venv/bin/python utils/predict_no_helmet_person.py \
      --dir /home/pzq/projects/VideoInspector/temp2/no-helmet \
      --model runs/detect/yolo26s_helm_soft_hat_20261103_1443/weights/best.pt \
      --compare runs/detect/yolo26s_helm_20261029_0656/weights/best.pt \
      --out /home/pzq/projects/VideoInspector/temp2/no-helmet_pred
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def green_boxes(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    b, g, r = cv2.split(img)
    mask = ((g > 140) & (g > r * 1.5) & (g > b * 1.5)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w > 30 and h > 30 and h > w * 0.9:
            out.append((x, y, x + w, y + h))
    return sorted(out, key=lambda z: (z[1], z[0]))


def clean_overlays(img: np.ndarray) -> np.ndarray:
    """Remove the green person border and thin red head box from the frame."""
    b, g, r = cv2.split(img)
    green = ((g > 140) & (g > r * 1.5) & (g > b * 1.5)).astype(np.uint8) * 255
    green = cv2.dilate(green, np.ones((3, 3), np.uint8), iterations=1)

    red = ((r > 180) & (g < 100) & (b < 100)).astype(np.uint8) * 255
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    red_outline = np.zeros_like(red)
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 8 or h < 8:
            continue
        # A rectangle outline has a low red-pixel fill ratio; a red shirt/cap does not.
        if float((red[y:y + h, x:x + w] > 0).mean()) < 0.30:
            red_outline[y:y + h, x:x + w] = np.maximum(
                red_outline[y:y + h, x:x + w], red[y:y + h, x:x + w]
            )
    return cv2.inpaint(img, np.maximum(green, red_outline), 3, cv2.INPAINT_TELEA)


def center_inside(box, person, margin=4) -> bool:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    px1, py1, px2, py2 = person
    return px1 - margin <= cx <= px2 + margin and py1 - margin <= cy <= py2 + margin


def run(model_path: str, frames: list[Path], args, out_dir: Path, tag: str):
    model = YOLO(model_path)
    box_map = {}
    if args.boxes_json:
        for item in json.loads(Path(args.boxes_json).read_text(encoding="utf-8")):
            key = item.get("clean_file") or item.get("file")
            box_map[key] = [tuple(int(v) for v in b) for b in item["bboxes"]]
    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in frames:
        original = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if original is None:
            print("skip unreadable", p)
            continue
        persons = box_map.get(p.name) or green_boxes(original)
        clean = clean_overlays(original)
        r = model.predict(clean, conf=args.conf, imgsz=args.imgsz, verbose=False, device=args.device)[0]
        dets = []
        for b in r.boxes.data.cpu().numpy():
            dets.append({
                "label": model.names[int(b[5])],
                "conf": round(float(b[4]), 4),
                "box": [round(float(v), 1) for v in b[:4]],
            })

        vis = clean.copy()
        for pi, person in enumerate(persons):
            assigned = [d for d in dets if center_inside(d["box"], person)]
            head = max([d["conf"] for d in assigned if d["label"] == "head"], default=0.0)
            helmet = max([d["conf"] for d in assigned if d["label"] == "helmet"], default=0.0)
            if helmet > 0:
                verdict = "helmet"
            elif head > 0:
                verdict = "head"
            else:
                verdict = "none"
            rows.append({
                "image": p.name,
                "person": pi,
                "person_box": list(person),
                "verdict": verdict,
                "head_conf": head,
                "helmet_conf": helmet,
                "detections": assigned,
            })
            px1, py1, px2, py2 = person
            if not args.hide_person_box:
                cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 220, 0), 2)
                cv2.putText(vis, f"p{pi}:{verdict}", (px1, max(14, py1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 255) if verdict == "helmet" else (0, 220, 0), 2)
            for d in assigned:
                x1, y1, x2, y2 = [int(v) for v in d["box"]]
                color = (0, 0, 255) if d["label"] == "helmet" else (255, 80, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis, f'{d["label"]} {d["conf"]:.2f}', (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
            str(out_dir / f"{p.stem}.jpg")
        )

    (out_dir / "predictions.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    counts = Counter(r["verdict"] for r in rows)
    print(f"[{tag}] persons={len(rows)} verdicts={dict(counts)}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boxes-json", default=None,
                    help="alarms.json with clean_file -> bboxes; avoids green-object false boxes")
    ap.add_argument("--hide-person-box", action="store_true")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="1")
    args = ap.parse_args()

    frames = sorted(Path(args.dir).glob("*.jpg"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    new_rows = run(args.model, frames, args, out / "new", "new")
    old_rows = run(args.compare, frames, args, out / "old", "old") if args.compare else []

    by_key = {(r["image"], r["person"]): r for r in new_rows}
    compare = {(r["image"], r["person"]): r for r in old_rows}
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "person", "new_verdict", "new_head_conf", "new_helmet_conf",
                    "old_verdict", "old_head_conf", "old_helmet_conf"])
        for key, r in sorted(by_key.items()):
            o = compare.get(key, {})
            w.writerow([key[0], key[1], r["verdict"], r["head_conf"], r["helmet_conf"],
                        o.get("verdict", ""), o.get("head_conf", ""), o.get("helmet_conf", "")])
    summary = {
        "frames": len(frames),
        "persons": len(new_rows),
        "model": args.model,
        "compare": args.compare,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "new_verdicts": dict(Counter(r["verdict"] for r in new_rows)),
        "old_verdicts": dict(Counter(r["verdict"] for r in old_rows)) if old_rows else {},
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
