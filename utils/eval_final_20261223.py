"""Fixed independent evaluation for current A/B/C final report (2026-12-23).

Test lists are frozen under experiments/final_eval_20261223/test_lists/.
Evaluates one model with fixed inference params and alarm logic on:
  - common_test (449 images): new-scene mAP50 / mAP50-95
  - V6 val (4,683 images): old-scene mAP50 / mAP50-95
  - helmet recall (common_test + V6 non-soft GT class1), bare recall (V6 non-soft class0),
    soft-hat metric (42 soft val images), dark subset of common_test (mean luminance <0.30),
    field false-alarm proxy (hard-sample 163 frames).

Usage:
  .venv/bin/python utils/eval_final_20261223.py --prepare-tests
  .venv/bin/python utils/eval_final_20261223.py --model <best.pt> --out <result.json>
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, json, shutil, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_finetune_20261222 as ev

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DS = DATA / "helm_finetune_dataset-20261221"
COMMON = DS / "common_test"
V6 = DATA / "helm-finetune-v6"
SOFT = DATA / "soft_hat"
HARD = DATA / "hard-sample"
EVAL_DIR = ROOT / "experiments" / "final_eval_20261223"
LISTS = EVAL_DIR / "test_lists"
OLD_LISTS = ROOT / "experiments/20261222-085142-finetune-plan-run-001/test_lists"
EVAL_PARAMS = dict(ev.EVAL_PARAMS)
DARK_LUM_THRESHOLD = 0.30
DARK_SUBSET_NAME = "common_test mean RGB luminance < 0.30 (fixed before A/B/C evaluation)"

def sha256(p: Path) -> str:
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()

def prepare():
    LISTS.mkdir(parents=True, exist_ok=True)
    # common_test fixed list from its manifest
    man = list(csv.DictReader(open(COMMON / "manifest.csv", encoding="utf-8-sig")))
    common_rows = []
    for r in man:
        common_rows.append({
            "image": f"images/{r['image']}",
            "label": f"labels/{Path(r['image']).stem}.txt",
            "boxes_head": r["head"], "boxes_helmet": r["helmet"],
            "source_image": r["source_image"],
        })
    ev.write_csv(LISTS / "common_test.csv", list(common_rows[0]), common_rows)
    # luminance-based fixed dark subset
    lums = []
    for r in common_rows:
        im = Image.open(COMMON / r["image"]).convert("RGB")
        im.thumbnail((128, 128))
        a = np.asarray(im, dtype=np.float32) / 255.0
        lum = float((0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).mean())
        lums.append(lum)
    dark_rows = []
    for r, lum in zip(common_rows, lums):
        if lum < DARK_LUM_THRESHOLD:
            dark_rows.append({**r, "mean_luminance": f"{lum:.6f}"})
    ev.write_csv(LISTS / "dark_test.csv", list(dark_rows[0]), dark_rows)
    # fixed old-scene / field lists copied verbatim from prior frozen protocol
    for name in ("v6_val_non_soft.csv", "v6_val_soft.csv", "field_false_alarm.csv", "field_video_reference.json"):
        shutil.copy2(OLD_LISTS / name, LISTS / name)
    all_files = sorted(p.name for p in LISTS.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = {
        "prepared_date": "2026-12-23", "timezone": "Asia/Hong_Kong",
        "purpose": "20261222 微调实验 A/B/C 当前重划分数据后的最终独立测试口径",
        "eval_params": EVAL_PARAMS,
        "detection_conf_for_subset_metrics": ev.DET_CONF,
        "match_iou": ev.MATCH_IOU,
        "alarm_logic": {
            "violation_label": "head", "head_conf": ev.ALARM_HEAD_THR,
            "compliant_label": "helmet", "compliant_conf": ev.ALARM_HELMET_THR,
            "compliant_cover": ev.ALARM_COVER,
        },
        "dark_definition": DARK_SUBSET_NAME,
        "counts": {
            "common_test_images": len(common_rows),
            "common_test_boxes_head": sum(int(r["boxes_head"]) for r in common_rows),
            "common_test_boxes_helmet": sum(int(r["boxes_helmet"]) for r in common_rows),
            "dark_test_images": len(dark_rows),
            "dark_test_boxes_head": sum(int(r["boxes_head"]) for r in dark_rows),
            "dark_test_boxes_helmet": sum(int(r["boxes_helmet"]) for r in dark_rows),
        },
        "list_sha256": {name: sha256(LISTS / name) for name in all_files},
    }
    (LISTS / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

def evaluate(model_path: str, out_path: Path, params: dict):
    common = list(csv.DictReader(open(LISTS / "common_test.csv", encoding="utf-8")))
    dark = list(csv.DictReader(open(LISTS / "dark_test.csv", encoding="utf-8")))
    v6_non = list(csv.DictReader(open(LISTS / "v6_val_non_soft.csv", encoding="utf-8")))
    v6_soft = list(csv.DictReader(open(LISTS / "v6_val_soft.csv", encoding="utf-8")))
    hard = list(csv.DictReader(open(LISTS / "field_false_alarm.csv", encoding="utf-8")))
    soft_counts = {p.stem: collections.Counter(s["label"] for s in json.loads(p.read_text(encoding="utf-8"))["shapes"]) for p in SOFT.glob("*.json")}
    common_rows = [{"image_path": COMMON / r["image"], "label_path": COMMON / r["label"], **r} for r in common]
    dark_keys = {str(COMMON / r["image"]) for r in dark}
    dark_rows = [r for r in common_rows if str(r["image_path"]) in dark_keys]
    v6_non_rows = [{"image_path": V6 / r["image"], "label_path": V6 / r["label"], **r} for r in v6_non]
    v6_soft_rows = [{"image_path": V6 / r["image"], "label_path": V6 / r["label"], **r} for r in v6_soft]
    v6_rows = v6_non_rows + v6_soft_rows
    hard_rows = [{"image_path": HARD / r["image"], "image_key": str(HARD / r["image"]), **r} for r in hard]
    all_paths = sorted({str(r["image_path"]) for r in common_rows + v6_rows + hard_rows})
    print("loading model", model_path, "images", len(all_paths), flush=True)
    model = YOLO(str(model_path))
    preds = ev.predict_images(model, [Path(p) for p in all_paths], params)
    new_map = ev.compute_map(common_rows, preds, params)
    old_map = ev.compute_map(v6_rows, preds, params)
    helmet_new = ev.match_stats(common_rows, preds, gt_class=1)
    helmet_old = ev.match_stats(v6_non_rows, preds, gt_class=1)
    helmet_all = ev.match_stats(common_rows + v6_non_rows, preds, gt_class=1)
    bare_old = ev.match_stats(v6_non_rows, preds, gt_class=0)
    head_new = ev.match_stats(common_rows, preds, gt_class=0)
    dark_all = ev.match_stats(dark_rows, preds, gt_class=None)
    dark_head = ev.match_stats(dark_rows, preds, gt_class=0)
    dark_helmet = ev.match_stats(dark_rows, preds, gt_class=1)
    soft_eval = ev.soft_hat_eval(v6_soft_rows, preds, soft_counts)
    field_eval = ev.field_false_alarm_eval(hard_rows, preds)
    vi_ref = json.loads((LISTS / "field_video_reference.json").read_text(encoding="utf-8"))
    result = {
        "model": str(model_path), "model_sha256": sha256(Path(model_path)),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "eval_params": params,
        "detection_conf_for_subset_metrics": ev.DET_CONF, "match_iou": ev.MATCH_IOU,
        "test_lists_manifest": str(LISTS / "manifest.json"),
        "metrics": {
            "new_scene_mAP50": new_map["mAP50"], "new_scene_mAP50_95": new_map["mAP50_95"],
            "new_scene_per_class": new_map["per_class"],
            "old_scene_mAP50": old_map["mAP50"], "old_scene_mAP50_95": old_map["mAP50_95"],
            "old_scene_per_class": old_map["per_class"],
            "helmet_recall": {**helmet_all, "common_test": helmet_new, "v6_non_soft": helmet_old},
            "bare_head_recall": bare_old,
            "common_test_head_recall_aux": head_new,
            "soft_hat_as_helmet_rate": soft_eval,
            "dark_miss_rate": {"images": len(dark_rows), "gt_boxes": dark_all["total"], "matched": dark_all["matched"],
                                "value": round(1 - dark_all["recall"], 5) if dark_all["recall"] is not None else None,
                                "head": dark_head, "helmet": dark_helmet},
            "field_false_alarm_rate": field_eval,
            "field_missed_alarm_rate": {"value": None, "status": "not_computed", "reference": vi_ref,
                "reason": "缺少固定完整现场真值事件集，按统一口径记 null，未编造"},
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print("saved:", out_path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-tests", action="store_true")
    ap.add_argument("--model"); ap.add_argument("--out"); ap.add_argument("--device", default="2")
    args = ap.parse_args()
    if args.prepare_tests:
        prepare(); return
    if not args.model or not args.out: raise SystemExit("--model and --out required")
    params = dict(EVAL_PARAMS); params["device"] = args.device
    evaluate(args.model, Path(args.out), params)
if __name__ == "__main__":
    main()
