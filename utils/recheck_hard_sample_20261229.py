"""Re-review hard-sample false alarms from 2026-11-20 onward with A/B/C/D.

Uses the same fixed inference params and production alarm logic as
experiments/final_eval_20261223/protocol.md (via eval_finetune_20261222).

Frame verdict:
  ALARM = at least one recorded person box is still judged no_helmet (head)
          by the alarm logic, i.e. the model disagrees with the false-alarm mark.
  PASS  = no person is judged no_helmet, i.e. agrees with the false-alarm mark.

Person status:
  violation             head conf>=0.5 centered in person, not covered by helmet>=0.5
  suppressed_by_helmet  head conf>=0.5 centered in person but covered by helmet>=0.5
  helmet                no violation candidate; helmet conf>=0.5 centered in person
  unconfirmed           none of the above (no helmet confirmation; could be a miss)

Usage:
  .venv/bin/python utils/recheck_hard_sample_20261229.py --device 2
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import time
from pathlib import Path

from ultralytics import YOLO

import eval_finetune_20261222 as ev

ROOT = Path(__file__).resolve().parent.parent
HARD = ROOT / "data/hard-sample"
OUT = ROOT / "experiments" / "hard_sample_recheck_20261229"
PARAMS = dict(ev.EVAL_PARAMS)
HEAD_THR = ev.ALARM_HEAD_THR
HELMET_THR = ev.ALARM_HELMET_THR
COVER_THR = ev.ALARM_COVER
MODELS = {
    "A": ROOT / "runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt",
    "B": ROOT / "runs/detect/yolo26s_helm_finetune_B_lr3e5_20261223_0842/weights/best.pt",
    "C": ROOT / "runs/detect/yolo26s_helm_finetune_C_lr3e5_20261223_0900/weights/best.pt",
    "D": ROOT / "runs/detect/yolo26s_helm_finetune_D_lr3e5_20261223_1754/weights/best.pt",
}
SINCE = "2026-11-20 00:00:00"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze_person(person_bbox, boxes) -> dict:
    px1, py1, px2, py2 = [float(v) for v in person_bbox]
    heads_ge = []
    heads_all = []
    helmets_ge = []
    helmets_all = []
    for b in boxes:
        x1, y1, x2, y2, conf, cls = [float(v) for v in b[:6]]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        box = [x1, y1, x2, y2]
        if int(cls) == 0:
            if px1 <= cx <= px2 and py1 <= cy <= py2:
                heads_all.append(conf)
                if conf >= HEAD_THR:
                    heads_ge.append((conf, box))
        else:
            if conf >= HELMET_THR:
                helmets_ge.append((conf, box))
                if px1 <= cx <= px2 and py1 <= cy <= py2:
                    helmets_all.append(conf)

    compliant = [box for _, box in helmets_ge]
    violation_conf = None
    for conf, head_box in heads_ge:
        if any(ev.cover_ratio(head_box, c) >= COVER_THR for c in compliant):
            continue
        if violation_conf is None or conf > violation_conf:
            violation_conf = conf

    if violation_conf is not None:
        status = "violation"
    elif heads_ge:
        status = "suppressed_by_helmet"
    elif helmets_all:
        status = "helmet"
    else:
        status = "unconfirmed"

    return {
        "status": status,
        "violation_conf": violation_conf,
        "max_head_conf_center": max(heads_all) if heads_all else None,
        "max_helmet_conf_center": max(helmets_all) if helmets_all else None,
        "head_ge05_center_count": len(heads_ge),
        "helmet_ge05_center_count": len([h for h in helmets_all if h >= HELMET_THR]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=SINCE)
    ap.add_argument("--device", default=PARAMS["device"])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = dict(PARAMS, device=args.device)

    rows = []
    with open(HARD / "manifest.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["eventTime"] < args.since:
                continue
            r = dict(r)
            r["image_path"] = HARD / r["clean_file"]
            if not r["image_path"].exists():
                raise FileNotFoundError(r["image_path"])
            r["person_boxes"] = ast.literal_eval(r["bboxes"])
            r["image_sha256"] = sha256_file(r["image_path"])
            rows.append(r)
    if not rows:
        raise SystemExit("no rows selected")

    selected_rows = [{
        "id": r["id"], "cameraId": r["cameraId"], "cameraName": r["cameraName"],
        "eventTime": r["eventTime"], "topConfidence": r["topConfidence"],
        "falseAlarmTime": r["falseAlarmTime"], "bboxes": r["bboxes"],
        "clean_file": r["clean_file"], "image_sha256": r["image_sha256"],
    } for r in rows]
    write_csv(out_dir / "selected_manifest.csv", selected_rows)

    frame_results = {r["id"]: {
        "id": r["id"], "cameraId": r["cameraId"], "cameraName": r["cameraName"],
        "eventTime": r["eventTime"], "topConfidence": r["topConfidence"],
        "image": r["clean_file"], "n_persons": len(r["person_boxes"]),
    } for r in rows}
    person_results = []
    model_meta = {}
    model_summary = {}
    legacy_summary = {}

    paths = [r["image_path"] for r in rows]
    for tag, model_path in MODELS.items():
        model_path = Path(model_path)
        model_sha = sha256_file(model_path)
        print(f"[{tag}] loading {model_path} sha256={model_sha}", flush=True)
        model = YOLO(str(model_path))
        preds = ev.predict_images(model, paths, params)
        del model

        counts = {"ALARM": 0, "PASS": 0}
        person_status = {"violation": 0, "suppressed_by_helmet": 0, "helmet": 0, "unconfirmed": 0}
        flagged_persons = 0
        for r in rows:
            boxes = preds[str(r["image_path"])]["boxes"]
            person_infos = []
            for idx, pb in enumerate(r["person_boxes"]):
                info = analyze_person(pb, boxes)
                person_infos.append(info)
                person_status[info["status"]] += 1
                if info["status"] == "violation":
                    flagged_persons += 1
                person_results.append({
                    "id": r["id"], "cameraId": r["cameraId"], "eventTime": r["eventTime"],
                    "person_idx": idx, "bbox": json.dumps(pb), "model": tag,
                    "status": info["status"],
                    "violation_conf": "" if info["violation_conf"] is None else round(info["violation_conf"], 5),
                    "max_head_conf_center": "" if info["max_head_conf_center"] is None else round(info["max_head_conf_center"], 5),
                    "max_helmet_conf_center": "" if info["max_helmet_conf_center"] is None else round(info["max_helmet_conf_center"], 5),
                    "head_ge05_center_count": info["head_ge05_center_count"],
                    "helmet_ge05_center_count": info["helmet_ge05_center_count"],
                })
            flagged = any(p["status"] == "violation" for p in person_infos)
            verdict = "ALARM" if flagged else "PASS"
            counts[verdict] += 1
            fr = frame_results[r["id"]]
            fr[f"{tag}_verdict"] = verdict
            fr[f"{tag}_flagged_persons"] = sum(p["status"] == "violation" for p in person_infos)
            fr[f"{tag}_helmet_persons"] = sum(p["status"] == "helmet" for p in person_infos)
            fr[f"{tag}_suppressed_persons"] = sum(p["status"] == "suppressed_by_helmet" for p in person_infos)
            fr[f"{tag}_unconfirmed_persons"] = sum(p["status"] == "unconfirmed" for p in person_infos)
            fr[f"{tag}_violation_max_conf"] = round(max(
                (p["violation_conf"] for p in person_infos if p["violation_conf"] is not None),
                default=0.0,
            ), 5) if flagged else ""

        legacy = ev.field_false_alarm_eval(rows, preds)
        assert legacy["frames_flagged"] == counts["ALARM"], (tag, legacy, counts)
        assert legacy["persons_flagged"] == flagged_persons, (tag, legacy, flagged_persons)
        legacy_summary[tag] = legacy
        model_meta[tag] = {"path": str(model_path), "sha256": model_sha}
        model_summary[tag] = {
            "frames": len(rows),
            "frames_flagged": counts["ALARM"],
            "frames_pass": counts["PASS"],
            "field_false_alarm_rate": round(counts["ALARM"] / len(rows), 5),
            "persons": sum(len(r["person_boxes"]) for r in rows),
            "persons_flagged": flagged_persons,
            "field_false_alarm_person_rate": round(flagged_persons / sum(len(r["person_boxes"]) for r in rows), 5),
            "person_status": person_status,
        }
        print(f"[{tag}] done: {counts}, persons={person_status}", flush=True)

    tags = list(MODELS)
    pattern_counts = {}
    consensus = {"all_pass": 0, "all_alarm": 0, "mixed": 0}
    for fr in frame_results.values():
        flagged_tags = [t for t in tags if fr[f"{t}_verdict"] == "ALARM"]
        key = "+".join(flagged_tags) if flagged_tags else "NONE"
        pattern_counts[key] = pattern_counts.get(key, 0) + 1
        if len(flagged_tags) == 0:
            consensus["all_pass"] += 1
        elif len(flagged_tags) == len(tags):
            consensus["all_alarm"] += 1
        else:
            consensus["mixed"] += 1
        fr["flagged_models"] = "+".join(flagged_tags) if flagged_tags else "NONE"
        fr["n_models_flagged"] = len(flagged_tags)

    agreement = {}
    for i, a in enumerate(tags):
        for b in tags[i + 1:]:
            pair = {"both_alarm": 0, "both_pass": 0, f"{a}_alarm_{b}_pass": 0, f"{a}_pass_{b}_alarm": 0}
            for fr in frame_results.values():
                va, vb = fr[f"{a}_verdict"], fr[f"{b}_verdict"]
                if va == "ALARM" and vb == "ALARM":
                    pair["both_alarm"] += 1
                elif va == "PASS" and vb == "PASS":
                    pair["both_pass"] += 1
                elif va == "ALARM":
                    pair[f"{a}_alarm_{b}_pass"] += 1
                else:
                    pair[f"{a}_pass_{b}_alarm"] += 1
            pair["same_verdict"] = pair["both_alarm"] + pair["both_pass"]
            pair["agreement_rate"] = round(pair["same_verdict"] / len(rows), 5)
            agreement[f"{a}-{b}"] = pair

    frame_cols = list(frame_results.values())[0].keys()
    write_csv(out_dir / "frame_results.csv", [{k: fr.get(k, "") for k in frame_cols} for fr in frame_results.values()])
    write_csv(out_dir / "person_results.csv", person_results)

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "timezone": "Asia/Hong_Kong",
        "since": args.since,
        "data": str(HARD),
        "eval_params": params,
        "alarm_logic": {
            "violation_label": "head", "head_conf": HEAD_THR,
            "compliant_label": "helmet", "compliant_conf": HELMET_THR,
            "compliant_cover": COVER_THR,
        },
        "models": model_meta,
        "selection": {
            "frames": len(rows),
            "persons": sum(len(r["person_boxes"]) for r in rows),
            "cameras": len({r["cameraId"] for r in rows}),
            "event_time_min": min(r["eventTime"] for r in rows),
            "event_time_max": max(r["eventTime"] for r in rows),
        },
        "frame_review": model_summary,
        "legacy_field_false_alarm_eval_check": legacy_summary,
        "consensus": consensus,
        "flagged_pattern_counts": dict(sorted(pattern_counts.items())),
        "pairwise_agreement": agreement,
        "files": {
            "selected_manifest": "selected_manifest.csv",
            "frame_results": "frame_results.csv",
            "person_results": "person_results.csv",
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["frame_review"], ensure_ascii=False, indent=2))
    print(json.dumps({"consensus": consensus, "flagged_pattern_counts": dict(sorted(pattern_counts.items()))}, ensure_ascii=False, indent=2))
    print("saved:", out_dir)


if __name__ == "__main__":
    main()
