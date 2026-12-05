"""Fetch the latest 100 no_helmet alarms, erase OSD safely, run the latest helmet model.

- erase the red person box and red label text (no_helmet / smoking) only,
  using a narrow red-pixel mask so head pixels are preserved
- run the latest 2-class helmet model on the cleaned full frame
- associate detections to the platform person bboxes
- save prediction images without any person box

Usage:
  .venv/bin/python utils/predict_latest_no_helmet.py \
      --out temp/no_helmet_100_20261104 \
      --work temp/no_helmet_100_run \
      --limit 100 --imgsz 1280
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PLATFORM = "http://192.168.1.24:6034/protal/ai-alarm"
ROOT = Path(__file__).resolve().parent.parent


def http_get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def fetch_alarms(limit: int) -> list[dict]:
    qs = urllib.parse.urlencode({"pageno": 1, "pagesize": limit, "alarmType": "no_helmet"})
    d = json.loads(http_get(f"{PLATFORM}/list?{qs}", timeout=30))
    return d["res"]["list"]


def label_area(x1, y1, x2, y2, w, h, text="no_helmet"):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    if y1 - th - 10 >= 0:
        return (max(0, x1 - 4), max(0, y1 - th - 12), min(w, x1 + tw + 12), max(0, y1 - 3))
    return (max(0, x1 - 4), min(h, y2 + 4), min(w, x1 + tw + 12), min(h, y2 + th + 14))


def clean_red_osd(img: np.ndarray, bboxes: list[list[int]]) -> np.ndarray:
    """Remove only red OSD pixels near the person-box lines and label text.

    A narrow band around the box and a text strip above/below the box are
    used, so the person's head/body pixels outside the red glyphs are kept.
    """
    h, w = img.shape[:2]
    b, g, r = cv2.split(img)
    red = ((r > 175) & (g < 105) & (b < 105)).astype(np.uint8) * 255
    mask = np.zeros((h, w), np.uint8)
    for bx1, by1, bx2, by2 in bboxes:
        x1, y1, x2, y2 = [int(v) for v in (bx1, by1, bx2, by2)]
        bands = np.zeros((h, w), np.uint8)
        t = 6
        cv2.rectangle(bands, (max(0, x1 - t), max(0, y1 - t)), (min(w, x2 + t), min(h, y1 + t)), 255, -1)
        cv2.rectangle(bands, (max(0, x1 - t), max(0, y2 - t)), (min(w, x2 + t), min(h, y2 + t)), 255, -1)
        cv2.rectangle(bands, (max(0, x1 - t), max(0, y1 - t)), (min(w, x1 + t), min(h, y2 + t)), 255, -1)
        cv2.rectangle(bands, (max(0, x2 - t), max(0, y1 - t)), (min(w, x2 + t), min(h, y2 + t)), 255, -1)
        text = np.zeros((h, w), np.uint8)
        lx1, ly1, lx2, ly2 = label_area(x1, y1, x2, y2, w, h)
        text[ly1:ly2, lx1:lx2] = 255
        mask = np.maximum(mask, red & np.maximum(bands, text))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(img, mask, 2, cv2.INPAINT_TELEA)


def inside(box, person, margin=4) -> bool:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    px1, py1, px2, py2 = person
    return px1 - margin <= cx <= px2 + margin and py1 - margin <= cy <= py2 + margin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "temp/no_helmet_100_20261104"))
    ap.add_argument("--work", default=str(ROOT / "temp/no_helmet_100_run"))
    ap.add_argument("--model", default=str(ROOT / "runs/detect/yolo26s_helm_soft_hat_20261103_1443/weights/best.pt"))
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default="1")
    args = ap.parse_args()

    out = Path(args.out)
    work = Path(args.work)
    if work.exists():
        shutil.rmtree(work)
    (work / "evidence").mkdir(parents=True)
    (work / "clean").mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)

    alarms = fetch_alarms(args.limit)
    print(f"alarms: {len(alarms)}")
    meta = []
    for i, a in enumerate(alarms, 1):
        dets = json.loads(a.get("detectionsJson") or "[]")
        persons = [d for d in dets if d.get("class") == "person" and d.get("bbox")]
        bboxes = [[int(round(v)) for v in d["bbox"]] for d in persons]
        if not bboxes:
            print(f"skip {a['id']}: no person bbox")
            continue
        raw = http_get(f"{PLATFORM}/evidence?path={urllib.parse.quote(a['framePath'])}")
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"skip {a['id']}: bad image")
            continue
        tag = f"cam{a['cameraId']}_{a['eventTime'].replace(':', '').replace(' ', '_')}_{a['id']}"
        (work / "evidence" / f"{tag}.jpg").write_bytes(raw)
        clean = clean_red_osd(img, bboxes)
        cv2.imencode(".jpg", clean, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
            str(work / "clean" / f"{tag}.jpg")
        )
        meta.append({
            "id": a["id"], "eventTime": a["eventTime"], "cameraId": a["cameraId"],
            "framePath": a["framePath"], "bboxes": bboxes, "file": f"{tag}.jpg",
        })
        if i % 10 == 0 or i == len(alarms):
            print(f"  downloaded {i}/{len(alarms)}")

    (work / "alarms.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    model = YOLO(args.model)
    rows = []
    for m in meta:
        img = cv2.imdecode(np.fromfile(str(work / "clean" / m["file"]), np.uint8), cv2.IMREAD_COLOR)
        r = model.predict(img, conf=args.conf, imgsz=args.imgsz, verbose=False, device=args.device)[0]
        dets = [{
            "label": model.names[int(b[5])],
            "conf": round(float(b[4]), 4),
            "box": [round(float(v), 1) for v in b[:4]],
        } for b in r.boxes.data.cpu().numpy()]
        vis = img.copy()
        for p in m["bboxes"]:
            assigned = [d for d in dets if inside(d["box"], p)]
            head = max([d["conf"] for d in assigned if d["label"] == "head"], default=0.0)
            helmet = max([d["conf"] for d in assigned if d["label"] == "helmet"], default=0.0)
            verdict = "helmet" if helmet > 0 else ("head" if head > 0 else "none")
            rows.append({
                "file": m["file"], "alarm_id": m["id"], "eventTime": m["eventTime"],
                "cameraId": m["cameraId"], "person_box": p, "verdict": verdict,
                "head_conf": head, "helmet_conf": helmet, "detections": assigned,
            })
            for d in assigned:
                x1, y1, x2, y2 = [int(v) for v in d["box"]]
                color = (0, 0, 255) if d["label"] == "helmet" else (255, 100, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis, f'{d["label"]} {d["conf"]:.2f}', (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(out / m["file"]))

    (work / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (work / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "alarm_id", "eventTime", "cameraId", "person_box",
                    "verdict", "head_conf", "helmet_conf"])
        for r in rows:
            w.writerow([r["file"], r["alarm_id"], r["eventTime"], r["cameraId"],
                        r["person_box"], r["verdict"], r["head_conf"], r["helmet_conf"]])
    summary = {
        "frames": len(meta), "persons": len(rows),
        "model": args.model, "imgsz": args.imgsz, "conf": args.conf,
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
    }
    (work / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"images -> {out}")


if __name__ == "__main__":
    main()
