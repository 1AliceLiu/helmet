"""Live-monitor an RTSP stream with the platform's own rule and save predictions to temp/.

Platform semantics (VideoInspector/server/pipeline/probe.py):
- person detector (yolo26n @ 640) at conf >= 0.6 defines the candidate people
- helmet detector (imgsz 960, pre-cluster 0.25) boxes whose centre falls inside a
  person box are associated to that person; rule no_helmet fires iff max(head) >= 0.5
- two helmet models are evaluated on every sampled frame; a person box is drawn RED
  when the two models disagree on the alarm decision, GREEN when they agree

Usage:
  .venv/bin/python utils/monitor_cam_live.py --self-check
  .venv/bin/python utils/monitor_cam_live.py --duration 3600
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "ERROR")
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import numpy as np
from ultralytics import YOLO

from predict_no_helmet_person import center_inside

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PERSON = "/home/pzq/projects/VideoInspector/deploy/models/person/yolo26n.pt"
DEFAULT_NEW = str(ROOT / "runs/detect/yolo26s_helm_soft_hat_20261105_0925/weights/best.pt")
DEFAULT_PROD = str(ROOT / "runs/detect/yolo26s_helm_20260804_0844/weights/best.pt")
DEFAULT_URL = "rtsp://118.140.234.166:8554/dahua1003159"  # AI Camera2669


def judge_person(person_box, dets, head_gate: float = 0.5) -> dict:
    """Platform rule: alarm iff a `head` box with conf >= head_gate has its centre inside."""
    inside = [d for d in dets if center_inside(d["box"], person_box)]
    head = max((d["conf"] for d in inside if d["label"] == "head"), default=0.0)
    helmet = max((d["conf"] for d in inside if d["label"] == "helmet"), default=0.0)
    alarm = head >= head_gate
    verdict = "ALARM(head)" if alarm else ("helmet" if helmet > 0 else ("head<0.5" if head > 0 else "none"))
    return {"alarm": alarm, "verdict": verdict, "head": round(head, 3),
            "helmet": round(helmet, 3), "boxes": inside}


def parse_dets(res, names) -> list[dict]:
    out = []
    for b in res.boxes.data.cpu().numpy():
        out.append({
            "label": names[int(b[5])],
            "conf": float(b[4]),
            "box": [round(float(v), 1) for v in b[:4]],
        })
    return out


def render_frame(frame: np.ndarray, people: list[dict], tag_new: str, tag_prod: str) -> np.ndarray:
    vis = frame.copy()
    for i, p in enumerate(people):
        x1, y1, x2, y2 = p["person_box"]
        n, o = p["new"], p["prod"]
        disagree = (n["alarm"] != o["alarm"]) or (n["verdict"] != o["verdict"])
        color = (0, 0, 255) if disagree else (0, 210, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        for d in n["boxes"]:
            bx1, by1, bx2, by2 = [int(v) for v in d["box"]]
            dc = (255, 90, 0) if d["label"] == "head" else (0, 180, 255)
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), dc, 2)
        t1 = f"p{i} {tag_new}:{n['verdict']}(h={n['head']:.2f},m={n['helmet']:.2f})"
        t2 = f"   {tag_prod}:{o['verdict']}(h={o['head']:.2f},m={o['helmet']:.2f})"
        ty = max(36, y1 - 6)
        cv2.putText(vis, t1, (x1, ty - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(vis, t2, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return vis


def trim_old_images(out_dir: Path, keep: int) -> None:
    jpgs = sorted(out_dir.glob("cam*.jpg"))
    for p in jpgs[:-keep]:
        p.unlink(missing_ok=True)


def self_check() -> None:
    person = (100, 100, 300, 500)
    # Platform rule: head=0.53 + helmet=0.37 in the same person -> MUST alarm (the cam2639 case)
    r = judge_person(person, [{"label": "head", "conf": 0.53, "box": [140, 110, 220, 190]},
                              {"label": "helmet", "conf": 0.37, "box": [140, 110, 220, 190]}])
    assert r["alarm"] is True and r["verdict"] == "ALARM(head)", r
    # head below 0.5 does NOT alarm even with no helmet
    r2 = judge_person(person, [{"label": "head", "conf": 0.48, "box": [140, 110, 220, 190]}])
    assert r2["alarm"] is False and r2["verdict"] == "head<0.5", r2
    # detection outside the person box is ignored
    r3 = judge_person(person, [{"label": "head", "conf": 0.9, "box": [10, 10, 40, 40]}])
    assert r3["alarm"] is False and r3["verdict"] == "none", r3
    print("self-check ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--cam", default="2669")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--person-model", default=DEFAULT_PERSON)
    ap.add_argument("--model", default=DEFAULT_NEW, help="candidate helmet model (v4)")
    ap.add_argument("--compare", default=DEFAULT_PROD, help="baseline helmet model (0804)")
    ap.add_argument("--out", default=str(ROOT / "temp/cam2669_live"))
    ap.add_argument("--device", default="1")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--person-conf", type=float, default=0.6)
    ap.add_argument("--det-conf", type=float, default=0.25)
    ap.add_argument("--head-gate", type=float, default=0.5)
    ap.add_argument("--every", type=float, default=2.0, help="seconds between evaluated frames")
    ap.add_argument("--duration", type=int, default=1800, help="total monitoring seconds")
    ap.add_argument("--save-all-persons", action="store_true",
                    help="save every frame that has a person (default: save all + copy disagreements)")
    ap.add_argument("--keep", type=int, default=400, help="rolling image cap in out/all/")
    args = ap.parse_args()

    if args.self_check:
        self_check()
        return

    out = Path(args.out)
    (out / "all").mkdir(parents=True, exist_ok=True)
    (out / "disagree").mkdir(parents=True, exist_ok=True)
    (out / "alarm_new").mkdir(parents=True, exist_ok=True)
    log_path = out / "records.jsonl"
    summary_path = out / "summary.json"

    pmodel = YOLO(args.person_model)
    m_new = YOLO(args.model)
    m_prod = YOLO(args.compare)
    tag_new = Path(args.model).parent.parent.name.replace("yolo26s_helm_", "")
    tag_prod = Path(args.compare).parent.parent.name.replace("yolo26s_helm_", "")
    print(f"monitoring cam{args.cam} -> {out}  new={tag_new}  prod={tag_prod}", flush=True)

    counts = Counter()
    flips = Counter()
    t_end = time.monotonic() + args.duration
    next_eval = 0.0

    while time.monotonic() < t_end:
        cap = cv2.VideoCapture(args.url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000,
        ])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            counts["reconnect"] += 1
            time.sleep(2.0)
            continue

        while time.monotonic() < t_end:
            ok, frame = cap.read()
            if not ok or frame is None:
                counts["read_Drop"] += 1
                break
            now = time.monotonic()
            if now < next_eval:
                continue
            next_eval = now + args.every
            counts["frames_sampled"] += 1

            pres = pmodel.predict(frame, conf=args.person_conf, classes=[0],
                                  imgsz=640, verbose=False, device=args.device)[0]
            pboxes = [[int(round(v)) for v in b[:4]]
                      for b in pres.boxes.data.cpu().numpy()]
            if not pboxes:
                counts["frames_no_person"] += 1
                continue

            counts["frames_with_person"] += 1
            r_new = m_new.predict(frame, conf=args.det_conf, imgsz=args.imgsz,
                                  verbose=False, device=args.device)[0]
            r_prod = m_prod.predict(frame, conf=args.det_conf, imgsz=args.imgsz,
                                    verbose=False, device=args.device)[0]
            d_new = parse_dets(r_new, m_new.names)
            d_prod = parse_dets(r_prod, m_prod.names)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            stem = f"cam{args.cam}_{ts}"
            people = []
            any_disagree = False
            any_new_alarm = False
            for pi, pb in enumerate(pboxes):
                jn = judge_person(pb, d_new, args.head_gate)
                jo = judge_person(pb, d_prod, args.head_gate)
                people.append({"person": pi, "person_box": pb, "new": jn, "prod": jo})
                counts["persons"] += 1
                flips[f"prod={jo['verdict']} -> new={jn['verdict']}"] += 1
                if jn["alarm"] != jo["alarm"] or jn["verdict"] != jo["verdict"]:
                    any_disagree = True
                if jn["alarm"]:
                    any_new_alarm = True

            vis = render_frame(frame, people, tag_new, tag_prod)
            ok_jpg, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok_jpg:
                (out / "all" / f"{stem}.jpg").write_bytes(buf.tobytes())
                trim_old_images(out / "all", args.keep)
                if any_disagree:
                    (out / "disagree" / f"{stem}.jpg").write_bytes(buf.tobytes())
                if any_new_alarm:
                    (out / "alarm_new" / f"{stem}.jpg").write_bytes(buf.tobytes())

            rec = {"ts": ts, "file": f"{stem}.jpg", "people": people}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if counts["frames_with_person"] % 10 == 0 or any_disagree:
                summary = {
                    "updated": ts,
                    "new_model": args.model,
                    "prod_model": args.compare,
                    "counts": dict(counts),
                    "pair_outcomes": dict(flips),
                }
                summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
                print(f"[{ts}] sampled={counts['frames_sampled']} "
                      f"with_person={counts['frames_with_person']} persons={counts['persons']} "
                      f"pairs={dict(flips)}", flush=True)

        cap.release()


if __name__ == "__main__":
    main()
