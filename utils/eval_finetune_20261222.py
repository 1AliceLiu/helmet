"""Fixed independent evaluation for 20261222 A/B/C comparison.

Prepares frozen test lists, then evaluates one model with fixed inference
parameters on:
  - new data test (120 images) mAP50 / mAP50-95
  - V6 val (4,683 images; independent old-scene regression) mAP50 / mAP50-95
  - helmet recall (new test + V6 non-soft GT helmet boxes)
  - bare-head recall (V6 non-soft GT class-0 boxes)
  - soft-hat-as-helmet rate / hat recall (42 soft_hat val images, JSON GT)
  - dark miss rate (new test source batch dark + night filename, 8 images)
  - field false-alarm proxy (data/hard-sample 163 platform false alarms)

Usage:
  .venv/bin/python utils/eval_finetune_20261222.py --prepare-tests
  .venv/bin/python utils/eval_finetune_20261222.py --model <best.pt> --out <result.json>
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
NEW = DATA / "helm_finetune_dataset-20261221"
V6 = DATA / "helm-finetune-v6"
SOFT = DATA / "soft_hat"
HARD = DATA / "hard-sample"
EVAL_DIR = ROOT / "experiments" / "20261222-085142-finetune-plan-run-001"
LISTS = EVAL_DIR / "test_lists"
VI = Path("/home/pzq/projects/VideoInspector")
FIELD_VIDEOS = [
    VI / "temp2/1001304/1001304_1.mp4",
    VI / "temp2/1001304/1001304 _2.mp4",
    VI / "temp/replay_2676/AI Camera (2676).mp4",
]
EVAL_PARAMS = {
    "imgsz": 960,
    "conf": 0.001,
    "iou": 0.7,
    "max_det": 300,
    "half": False,
    "agnostic_nms": False,
    "device": "2",
}
DET_CONF = 0.35       # threshold for fixed subset recall / miss metrics
MATCH_IOU = 0.5
ALARM_HEAD_THR = 0.5
ALARM_HELMET_THR = 0.5
ALARM_COVER = 0.5


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_boxes(path: Path, w: int, h: int) -> list[tuple[int, list[float]]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c, cx, cy, bw, bh = line.split()
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        out.append((int(c), [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    return out


def label_counts(path: Path) -> tuple[int, int]:
    c = collections.Counter(line.split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return c["0"], c["1"]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def prepare_tests() -> None:
    LISTS.mkdir(parents=True, exist_ok=True)
    man = list(csv.DictReader(open(NEW / "split_manifest.csv", encoding="utf-8")))
    new_test = []
    for r in man:
        if r["split"] != "test":
            continue
        new_test.append({
            "image": r["image"], "label": r["label"], "source_batch": r["source_batch"],
            "group": r["group"], "boxes_head": r["boxes_head"], "boxes_helmet": r["boxes_helmet"],
        })
    write_csv(LISTS / "new_test.csv", list(new_test[0]), new_test)
    dark = [r for r in new_test if r["source_batch"] == "b1215" or "night" in r["image"].lower()]
    write_csv(LISTS / "dark_test.csv", list(dark[0]), dark)

    non_soft, soft_rows = [], []
    soft_counts = {
        p.stem: collections.Counter(s["label"] for s in json.loads(p.read_text(encoding="utf-8"))["shapes"])
        for p in SOFT.glob("*.json")
    }
    for p in sorted((V6 / "images/val").iterdir()):
        lp = V6 / "labels/val" / (p.stem + ".txt")
        hh, he = label_counts(lp)
        if p.name.startswith("soft_"):
            stem = p.stem[5:]
            c = soft_counts[stem]
            soft_rows.append({
                "image": f"images/val/{p.name}", "label": f"labels/val/{p.stem}.txt",
                "json_stem": stem, "hat_boxes": c["hat"], "head_boxes": c["head"], "helmet_boxes": c["helmet"],
            })
        else:
            non_soft.append({"image": f"images/val/{p.name}", "label": f"labels/val/{p.stem}.txt", "boxes_head": hh, "boxes_helmet": he})
    write_csv(LISTS / "v6_val_non_soft.csv", list(non_soft[0]), non_soft)
    write_csv(LISTS / "v6_val_soft.csv", list(soft_rows[0]), soft_rows)

    hard_rows = []
    for r in csv.DictReader(open(HARD / "manifest.csv", encoding="utf-8-sig")):
        hard_rows.append({
            "id": r["id"], "cameraId": r["cameraId"], "eventTime": r["eventTime"],
            "image": r["clean_file"], "bboxes": r["bboxes"],
        })
    write_csv(LISTS / "field_false_alarm.csv", list(hard_rows[0]), hard_rows)

    videos = []
    for p in FIELD_VIDEOS:
        videos.append({"path": str(p), "exists": p.exists(), "sha256": sha256_file(p) if p.exists() else None,
                       "size": p.stat().st_size if p.exists() else None})
    vi_ref = {
        "note": "固定现场视频/事件参考集；缺少完整逐帧真值标注，现场漏报警率暂不计算（待第7步或补齐标注后按相同流程运行）",
        "videos": videos,
        "events_summary": str(VI / "temp/1001304-nohelmet-20261205/summary.md"),
        "events_summary_exists": (VI / "temp/1001304-nohelmet-20261205/summary.md").exists(),
        "manual_event_check": [
            {"video": "1001304_1", "event": 1, "time_offset_s": 134.66, "manual": "likely_true_positive"},
            {"video": "1001304_1", "event": 2, "time_offset_s": 266.82, "manual": "likely_false_positive"},
            {"video": "1001304_2", "event": 3, "time_offset_s": 249.06, "manual": "likely_false_positive"},
        ],
        "replay_2676_events": 0,
        "status": "fixed_reference_not_evaluated_in_step4",
    }
    (LISTS / "field_video_reference.json").write_text(json.dumps(vi_ref, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    all_files = sorted(p.name for p in LISTS.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = {
        "prepared_date": "2026-12-22",
        "timezone": "Asia/Hong_Kong",
        "purpose": "20261222 微调对比实验 A/B/C 固定独立测试清单与评测口径",
        "eval_params": EVAL_PARAMS,
        "detection_conf_for_subset_metrics": DET_CONF,
        "match_iou": MATCH_IOU,
        "alarm_logic": {
            "violation_label": "head", "head_conf": ALARM_HEAD_THR,
            "compliant_label": "helmet", "compliant_conf": ALARM_HELMET_THR,
            "compliant_cover": ALARM_COVER, "person_box_source": "hard-sample manifest recorded person bboxes",
        },
        "counts": {
            "new_test_images": len(new_test),
            "new_test_boxes_head": sum(int(r["boxes_head"]) for r in new_test),
            "new_test_boxes_helmet": sum(int(r["boxes_helmet"]) for r in new_test),
            "v6_val_non_soft_images": len(non_soft),
            "v6_val_non_soft_boxes_head": sum(r["boxes_head"] for r in non_soft),
            "v6_val_non_soft_boxes_helmet": sum(r["boxes_helmet"] for r in non_soft),
            "v6_val_soft_images": len(soft_rows),
            "v6_val_soft_boxes": {
                "hat": sum(r["hat_boxes"] for r in soft_rows),
                "head": sum(r["head_boxes"] for r in soft_rows),
                "helmet": sum(r["helmet_boxes"] for r in soft_rows),
            },
            "dark_test_images": len(dark),
            "dark_test_boxes": sum(int(r["boxes_helmet"]) for r in dark),
            "field_false_alarm_frames": len(hard_rows),
            "field_false_alarm_persons": sum(len(ast.literal_eval(r["bboxes"])) for r in hard_rows),
        },
        "list_sha256": {name: sha256_file(LISTS / name) for name in all_files},
    }
    (LISTS / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("prepared test lists:", LISTS)
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def predict_images(model: YOLO, paths: list[Path], params: dict, chunk: int = 16) -> dict[str, dict]:
    out = {}
    t0 = time.time()
    for start in range(0, len(paths), chunk):
        batch = paths[start:start + chunk]
        results = model.predict(
            [str(p) for p in batch], imgsz=params["imgsz"], conf=params["conf"], iou=params["iou"],
            max_det=params["max_det"], half=params["half"], device=params["device"],
            agnostic_nms=params["agnostic_nms"], verbose=False, rect=False, augment=False,
        )
        for p, r in zip(batch, results):
            data = r.boxes.data.cpu().numpy() if r.boxes is not None else np.zeros((0, 6))
            out[str(p)] = {"shape": tuple(int(x) for x in r.orig_shape), "boxes": data}
        if start % (chunk * 50) == 0:
            print(f"  predicted {min(start + chunk, len(paths))}/{len(paths)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"  predicted all {len(paths)} in {time.time() - t0:.1f}s", flush=True)
    return out


def compute_map(records: list[dict], preds: dict, params: dict) -> dict:
    thresholds = np.linspace(0.5, 0.95, 10)
    tp_cols, conf_all, pcls_all, gt_cls_all = [], [], [], []
    for r in records:
        pr = preds[str(r["image_path"])]
        boxes = pr["boxes"]
        h, w = pr["shape"]
        gts = label_boxes(r["label_path"], w, h)
        gt_cls_all.extend(g[0] for g in gts)
        if len(boxes) == 0:
            continue
        pb = boxes[:, :4].astype(np.float32)
        pc = boxes[:, 4].astype(np.float32)
        pcls = boxes[:, 5].astype(np.int32)
        order = np.argsort(-pc)
        pb, pc, pcls = pb[order], pc[order], pcls[order]
        imat = iou_matrix(pb, np.array([g[1] for g in gts], dtype=np.float32)) if gts else np.zeros((len(pb), 0), dtype=np.float32)
        gcls = np.array([g[0] for g in gts], dtype=np.int32) if gts else np.zeros(0, dtype=np.int32)
        tp = np.zeros((len(pb), len(thresholds)), dtype=np.float32)
        for j, thr in enumerate(thresholds):
            used = np.zeros(len(gts), dtype=bool)
            for pi in range(len(pb)):
                best_i, best_v = -1, 0.0
                for gi in range(len(gts)):
                    if used[gi] or gcls[gi] != pcls[pi]:
                        continue
                    v = float(imat[pi, gi])
                    if v > best_v:
                        best_v, best_i = v, gi
                if best_i >= 0 and best_v >= thr:
                    used[best_i] = True
                    tp[pi, j] = 1.0
        tp_cols.append(tp)
        conf_all.append(pc)
        pcls_all.append(pcls)
    target_cls = np.array(gt_cls_all, dtype=np.int32)
    if not tp_cols or target_cls.size == 0:
        return {"mAP50": 0.0, "mAP50_95": 0.0, "per_class": {}}
    tp = np.concatenate(tp_cols, axis=0)
    conf = np.concatenate(conf_all, axis=0)
    pcls = np.concatenate(pcls_all, axis=0)
    tp, fp, p, r, f1, ap, unique_classes, *_ = ap_per_class(tp, conf, pcls, target_cls, plot=False)
    names = ["head", "helmet"]
    per_class = {}
    for idx, c in enumerate(unique_classes):
        per_class[names[int(c)]] = {"AP50": round(float(ap[idx, 0]), 5), "AP50_95": round(float(ap[idx].mean()), 5)}
    return {
        "mAP50": round(float(ap[:, 0].mean()), 5),
        "mAP50_95": round(float(ap.mean()), 5),
        "per_class": per_class,
    }


def match_stats(rows: list[dict], preds: dict, gt_class: int | None = None, conf_thr: float = DET_CONF, iou_thr: float = MATCH_IOU) -> dict:
    total = matched = 0
    for r in rows:
        pr = preds[str(r["image_path"])]
        h, w = pr["shape"]
        gts = label_boxes(r["label_path"], w, h)
        if gt_class is not None:
            gts = [g for g in gts if g[0] == gt_class]
        total += len(gts)
        if not gts:
            continue
        boxes = pr["boxes"]
        if len(boxes) == 0:
            continue
        keep = boxes[:, 4] >= conf_thr
        boxes = boxes[keep]
        if len(boxes) == 0:
            continue
        order = np.argsort(-boxes[:, 4])
        boxes = boxes[order]
        gte = np.array([g[1] for g in gts], dtype=np.float32)
        imat = iou_matrix(boxes[:, :4].astype(np.float32), gte)
        used = np.zeros(len(gts), dtype=bool)
        for pi in range(len(boxes)):
            pc = int(boxes[pi, 5])
            best_i, best_v = -1, 0.0
            for gi, g in enumerate(gts):
                if used[gi] or g[0] != pc:
                    continue
                v = float(imat[pi, gi])
                if v > best_v:
                    best_v, best_i = v, gi
            if best_i >= 0 and best_v >= iou_thr:
                used[best_i] = True
                matched += 1
    return {"matched": matched, "total": total, "recall": round(matched / total, 5) if total else None}


def soft_hat_eval(rows: list[dict], preds: dict, soft_counts: dict) -> dict:
    total = hat_total = hat_head = hat_helmet = hat_miss = 0
    for r in rows:
        pr = preds[str(r["image_path"])]
        h, w = pr["shape"]
        doc = json.loads((SOFT / f"{r['json_stem']}.json").read_text(encoding="utf-8"))
        gts = []
        for s in doc["shapes"]:
            xs = [pt[0] for pt in s["points"]]
            ys = [pt[1] for pt in s["points"]]
            gts.append((s["label"], [min(xs), min(ys), max(xs), max(ys)]))
        boxes = pr["boxes"]
        boxes = boxes[boxes[:, 4] >= DET_CONF] if len(boxes) else boxes
        if len(boxes):
            boxes = boxes[np.argsort(-boxes[:, 4])]
        matched = {}
        used_gt = set()
        if len(boxes) and gts:
            imat = iou_matrix(boxes[:, :4].astype(np.float32), np.array([g[1] for g in gts], dtype=np.float32))
            for pi in range(len(boxes)):
                best_i, best_v = -1, 0.0
                for gi in range(len(gts)):
                    if gi in used_gt:
                        continue
                    v = float(imat[pi, gi])
                    if v > best_v:
                        best_v, best_i = v, gi
                if best_i >= 0 and best_v >= MATCH_IOU:
                    used_gt.add(best_i)
                    matched[best_i] = "helmet" if int(boxes[pi, 5]) == 1 else "head"
        for gi, (sem, _) in enumerate(gts):
            if sem != "hat":
                continue
            hat_total += 1
            p = matched.get(gi, "miss")
            if p == "helmet":
                hat_helmet += 1
            elif p == "head":
                hat_head += 1
            else:
                hat_miss += 1
    return {
        "soft_hat_gt_boxes": hat_total,
        "hat_pred_head": hat_head,
        "hat_pred_helmet": hat_helmet,
        "hat_miss": hat_miss,
        "soft_hat_as_helmet_rate": round(hat_helmet / hat_total, 5) if hat_total else None,
        "soft_hat_recall_as_nonhelmet": round(hat_head / hat_total, 5) if hat_total else None,
    }


def cover_ratio(inner, outer) -> float:
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return (ix * iy / area) if area > 0 else 0.0


def match_violation(person_bbox, boxes) -> float | None:
    px1, py1, px2, py2 = person_bbox
    best = None
    compliant = [b for b in boxes if b["label"] != "head" and b["conf"] >= ALARM_HELMET_THR]
    for b in boxes:
        if b["label"] != "head" or b["conf"] < ALARM_HEAD_THR:
            continue
        x1, y1, x2, y2 = b["bbox"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if px1 <= cx <= px2 and py1 <= cy <= py2:
            if any(cover_ratio(b["bbox"], c["bbox"]) >= ALARM_COVER for c in compliant):
                continue
            if best is None or b["conf"] > best:
                best = b["conf"]
    return best


def field_false_alarm_eval(rows: list[dict], preds: dict) -> dict:
    frame_flagged = 0
    person_total = person_flagged = 0
    for r in rows:
        pr = preds[str(r["image_path"])]
        boxes = pr["boxes"]
        dets = [{
            "label": "helmet" if int(b[5]) == 1 else "head",
            "conf": float(b[4]),
            "bbox": [float(v) for v in b[:4]],
        } for b in boxes]
        pboxes = ast.literal_eval(r["bboxes"])
        flagged = False
        for pb in pboxes:
            person_total += 1
            if match_violation(pb, dets) is not None:
                person_flagged += 1
                flagged = True
        if flagged:
            frame_flagged += 1
    return {
        "frames_flagged": frame_flagged,
        "frames": len(rows),
        "field_false_alarm_rate": round(frame_flagged / len(rows), 5) if rows else None,
        "persons_flagged": person_flagged,
        "persons": person_total,
        "field_false_alarm_person_rate": round(person_flagged / person_total, 5) if person_total else None,
    }


def evaluate(model_path: str, out_path: Path, params: dict) -> None:
    model_file = Path(model_path)
    model_sha = sha256_file(model_file)
    new_test = list(csv.DictReader(open(LISTS / "new_test.csv", encoding="utf-8")))
    dark = list(csv.DictReader(open(LISTS / "dark_test.csv", encoding="utf-8")))
    v6_non = list(csv.DictReader(open(LISTS / "v6_val_non_soft.csv", encoding="utf-8")))
    v6_soft = list(csv.DictReader(open(LISTS / "v6_val_soft.csv", encoding="utf-8")))
    hard = list(csv.DictReader(open(LISTS / "field_false_alarm.csv", encoding="utf-8")))
    soft_counts = {p.stem: collections.Counter(s["label"] for s in json.loads(p.read_text(encoding="utf-8"))["shapes"])
                   for p in SOFT.glob("*.json")}

    # Resolve absolute paths; fixed lists use dataset-relative paths.
    new_rows = [{"image_path": NEW / r["image"], "label_path": NEW / r["label"], **r} for r in new_test]
    dark_paths = {str(NEW / r["image"]) for r in dark}
    dark_rows = [r for r in new_rows if str(r["image_path"]) in dark_paths]
    v6_non_rows = [{"image_path": V6 / r["image"], "label_path": V6 / r["label"], **r} for r in v6_non]
    v6_soft_rows = [{"image_path": V6 / r["image"], "label_path": V6 / r["label"], **r} for r in v6_soft]
    hard_rows = [{"image_path": HARD / r["image"], "image_key": str(HARD / r["image"]), **r} for r in hard]
    v6_rows = v6_non_rows + v6_soft_rows

    new_paths = sorted({str(r["image_path"]) for r in new_rows})
    v6_paths = sorted({str(r["image_path"]) for r in v6_rows})
    hard_paths = sorted({str(r["image_path"]) for r in hard_rows})

    print("loading model", model_path, flush=True)
    model = YOLO(str(model_file))
    all_paths = sorted(set(new_paths + v6_paths + hard_paths))
    print("unique images to predict:", len(all_paths), flush=True)
    preds = predict_images(model, [Path(p) for p in all_paths], params)

    t0 = time.time()
    print("computing mAP / subset metrics...", flush=True)
    # For hard rows, map image_path key; predict returns same str path.
    new_map = compute_map(new_rows, preds, params)
    old_map = compute_map(v6_rows, preds, params)
    helmet_new = match_stats(new_rows, preds, gt_class=1)
    helmet_old = match_stats(v6_non_rows, preds, gt_class=1)
    helmet_all = match_stats(new_rows + v6_non_rows, preds, gt_class=1)
    bare_old = match_stats(v6_non_rows, preds, gt_class=0)
    dark_eval = match_stats(dark_rows, preds, gt_class=1)
    dark_miss = round(1 - dark_eval["recall"], 5) if dark_eval["recall"] is not None else None
    soft_eval = soft_hat_eval(v6_soft_rows, preds, soft_counts)
    field_eval = field_false_alarm_eval(hard_rows, preds)
    print("subset metrics done in", round(time.time() - t0, 1), "s", flush=True)

    vi_ref_path = LISTS / "field_video_reference.json"
    vi_ref = json.loads(vi_ref_path.read_text(encoding="utf-8")) if vi_ref_path.exists() else {}
    result = {
        "model": str(model_file),
        "model_sha256": model_sha,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "eval_params": params,
        "detection_conf_for_subset_metrics": DET_CONF,
        "match_iou": MATCH_IOU,
        "test_lists_manifest": str(LISTS / "manifest.json"),
        "metrics": {
            "new_scene_mAP50": new_map["mAP50"],
            "new_scene_mAP50_95": new_map["mAP50_95"],
            "new_scene_per_class": new_map["per_class"],
            "old_scene_mAP50": old_map["mAP50"],
            "old_scene_mAP50_95": old_map["mAP50_95"],
            "old_scene_per_class": old_map["per_class"],
            "helmet_recall": {**helmet_all, "new_test": helmet_new, "v6_non_soft": helmet_old},
            "bare_head_recall": bare_old,
            "soft_hat_as_helmet_rate": soft_eval,
            "dark_miss_rate": {"images": len(dark_rows), "gt_boxes": dark_eval["total"],
                                "matched": dark_eval["matched"], "value": dark_miss},
            "field_false_alarm_rate": field_eval,
            "field_missed_alarm_rate": {
                "value": None,
                "status": "not_computed",
                "reference": vi_ref,
                "reason": "现有硬样本集仅含平台标记误报；完整现场真值事件集/视频漏报标注未固化，按方案不编造数值",
            },
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print("saved:", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-tests", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--device", default=EVAL_PARAMS["device"])
    ap.add_argument("--imgsz", type=int, default=EVAL_PARAMS["imgsz"])
    ap.add_argument("--conf", type=float, default=EVAL_PARAMS["conf"])
    ap.add_argument("--iou", type=float, default=EVAL_PARAMS["iou"])
    ap.add_argument("--max-det", type=int, default=EVAL_PARAMS["max_det"])
    args = ap.parse_args()
    if args.prepare_tests:
        prepare_tests()
        return
    if not args.model or not args.out:
        raise SystemExit("--model and --out required (or use --prepare-tests)")
    params = dict(EVAL_PARAMS)
    params.update({"device": args.device, "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou, "max_det": args.max_det})
    evaluate(args.model, Path(args.out), params)


if __name__ == "__main__":
    main()
