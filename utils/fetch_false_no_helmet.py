#!/usr/bin/env python3
"""Fetch no_helmet alarms marked as false alarms and build a hard-sample folder.

Platform API (internal VideoInspector alarm service):
  GET /protal/ai-alarm/list?alarmType=no_helmet&falseAlarm=1
  GET /protal/ai-alarm/evidence?path=<framePath>

The evidence image contains the red OSD person box and a red "no_helmet"
label.  This script saves:

  raw/<cam>_<time>_<id>.jpg     exact platform evidence
  images/<cam>_<time>_<id>.jpg  OSD erased (no red box/label, no green box)
  alarms.json                   raw API records
  manifest.csv                  one row per alarm

Usage:
  .venv/bin/python utils/fetch_false_no_helmet.py --limit 5 --out /tmp/helmet_fp_test
  .venv/bin/python utils/fetch_false_no_helmet.py
"""

from __future__ import annotations

import argparse
import csv
import json
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE = "http://192.168.1.24:6034/protal/ai-alarm"
DEFAULT_OUT = ROOT / "data" / "hard-sample"
LABEL = "no_helmet"


def http_get(url: str, timeout: int = 60, insecure: bool = False) -> bytes:
    context = ssl._create_unverified_context() if insecure else None
    last: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=context) as r:
                return r.read()
        except Exception as exc:  # noqa: BLE001 - report the last network error
            last = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed: {url}: {last}") from last


def fetch_alarms(
    base: str,
    limit: int | None,
    insecure: bool,
    start_time: str | None = None,
    end_time: str | None = None,
) -> list[dict]:
    rows: list[dict] = []
    page = 1
    while True:
        qs = urllib.parse.urlencode(
            {
                "pageno": page,
                "pagesize": 500,
                "alarmType": "no_helmet",
                "falseAlarm": 1,
            }
        )
        data = json.loads(http_get(f"{base}/list?{qs}", insecure=insecure))
        res = data.get("data") or data.get("res") or {}
        batch = res.get("list", [])
        total = int(res.get("total", 0))
        rows.extend(batch)
        if not batch or len(rows) >= total:
            break
        page += 1
    if start_time:
        rows = [row for row in rows if row.get("eventTime", "") >= start_time]
    if end_time:
        rows = [row for row in rows if row.get("eventTime", "") <= end_time]
    rows.sort(key=lambda row: row.get("eventTime", ""))
    return rows[:limit] if limit else rows


def label_rect(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
    (tw, th), _ = cv2.getTextSize(LABEL, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    ty = y1 - 8
    if ty - th - 8 >= 0:
        return (max(0, x1 - 6), max(0, ty - th - 10), min(w - 1, x1 + tw + 10), min(h - 1, ty + 8))
    return (max(0, x1 - 6), min(h - 1, y2 + 8), min(w - 1, x1 + tw + 10), min(h - 1, y2 + th + 16))


def clean_frame(img: np.ndarray, bboxes: list[list[int]]) -> np.ndarray:
    """Erase only red OSD pixels near the box/label; preserve the person."""
    h, w = img.shape[:2]
    red = cv2.inRange(img, np.array((0, 0, 150)), np.array((90, 90, 255)))
    band = np.zeros((h, w), np.uint8)
    # Keep the search band tight so red scene objects near the box survive.
    t = max(3, round(min(w, h) * 0.004))
    for bx1, by1, bx2, by2 in bboxes:
        x1, y1, x2, y2 = [int(v) for v in (bx1, by1, bx2, by2)]
        cv2.rectangle(band, (max(0, x1 - t), max(0, y1 - t)),
                      (min(w - 1, x2 + t), min(h - 1, y1 + t)), 255, -1)
        cv2.rectangle(band, (max(0, x1 - t), max(0, y2 - t)),
                      (min(w - 1, x2 + t), min(h - 1, y2 + t)), 255, -1)
        cv2.rectangle(band, (max(0, x1 - t), max(0, y1 - t)),
                      (min(w - 1, x1 + t), min(h - 1, y2 + t)), 255, -1)
        cv2.rectangle(band, (max(0, x2 - t), max(0, y1 - t)),
                      (min(w - 1, x2 + t), min(h - 1, y2 + t)), 255, -1)
        lx1, ly1, lx2, ly2 = label_rect(x1, y1, x2, y2, w, h)
        cv2.rectangle(band, (max(0, lx1 - 2), max(0, ly1 - 2)),
                      (min(w - 1, lx2 + 2), min(h - 1, ly2 + 2)), 255, -1)
    mask = cv2.bitwise_and(red, band)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)


def person_bboxes(record: dict) -> list[list[int]]:
    try:
        dets = json.loads(record.get("detectionsJson") or "[]")
    except json.JSONDecodeError:
        return []
    boxes: list[list[int]] = []
    for det in dets:
        if det.get("class") != "person" or not det.get("bbox"):
            continue
        boxes.append([int(round(v)) for v in det["bbox"]])
    return boxes


def tag_of(record: dict) -> str:
    stamp = record["eventTime"].replace(":", "").replace(" ", "_").replace("-", "")
    return f"cam{record['cameraId']}_{stamp}_{record['id']}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch no_helmet false alarms as hard samples")
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0, help="0 = all marked false alarms")
    ap.add_argument("--start-time", default=None, help="Keep alarms with eventTime >= this value")
    ap.add_argument("--end-time", default=None, help="Keep alarms with eventTime <= this value")
    ap.add_argument("--insecure", action="store_true", help="skip TLS verification (https only)")
    args = ap.parse_args()

    out: Path = args.out
    raw_dir = out / "raw"
    clean_dir = out / "images"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    alarms = fetch_alarms(
        args.base_url, args.limit or None, args.insecure,
        start_time=args.start_time, end_time=args.end_time,
    )
    print(f"marked no_helmet false alarms: {len(alarms)}")

    rows: list[dict] = []
    failures: list[dict] = []
    for i, alarm in enumerate(alarms, 1):
        tag = tag_of(alarm)
        bboxes = person_bboxes(alarm)
        raw_path = raw_dir / f"{tag}.jpg"
        clean_path = clean_dir / f"{tag}.jpg"
        status = "ok"
        try:
            raw = http_get(
                f"{args.base_url}/evidence?path={urllib.parse.quote(alarm['framePath'])}",
                insecure=args.insecure,
            )
            raw_path.write_bytes(raw)
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                status = "decode_failed"
            elif not bboxes:
                status = "no_person_bbox"
            else:
                clean = clean_frame(img, bboxes)
                cv2.imencode(".jpg", clean, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(clean_path))
        except Exception as exc:  # noqa: BLE001 - keep the batch going
            status = f"error: {exc}"
            failures.append({"id": alarm["id"], "cameraId": alarm["cameraId"],
                             "eventTime": alarm["eventTime"], "error": str(exc)})

        rows.append(
            {
                "id": alarm["id"],
                "alarmType": alarm.get("alarmType", ""),
                "cameraId": alarm.get("cameraId", ""),
                "cameraName": alarm.get("cameraName", ""),
                "eventTime": alarm.get("eventTime", ""),
                "topConfidence": alarm.get("topConfidence", ""),
                "framePath": alarm.get("framePath", ""),
                "falseAlarmTime": alarm.get("falseAlarmTime") or "",
                "falseAlarmRemark": alarm.get("falseAlarmRemark") or "",
                "bboxes": json.dumps(bboxes, ensure_ascii=False),
                "detectionsJson": alarm.get("detectionsJson") or "",
                "raw_file": str(raw_path.relative_to(out)) if raw_path.exists() else "",
                "clean_file": str(clean_path.relative_to(out)) if clean_path.exists() else "",
                "clean_status": status,
            }
        )
        if i % 10 == 0 or i == len(alarms):
            print(f"  {i}/{len(alarms)}")

    (out / "alarms.json").write_text(
        json.dumps(alarms, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = list(rows[0].keys()) if rows else [
        "id", "alarmType", "cameraId", "cameraName", "eventTime", "topConfidence",
        "framePath", "falseAlarmTime", "falseAlarmRemark", "bboxes", "detectionsJson",
        "raw_file", "clean_file", "clean_status",
    ]
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / "failures.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"raw: {len(list(raw_dir.glob('*.jpg')))}")
    print(f"clean: {len(list(clean_dir.glob('*.jpg')))}")
    print(f"manifest: {out / 'manifest.csv'}")
    print(f"failures: {len(failures)}")


if __name__ == "__main__":
    main()
