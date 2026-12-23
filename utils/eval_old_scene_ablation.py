"""Evaluate fixed old-scene (V6 val) metrics for LR ablation runs."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import csv
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_finetune_20261222 as ev

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="2")
    args = ap.parse_args()
    params = dict(ev.EVAL_PARAMS); params["device"] = args.device
    v6_non = list(csv.DictReader(open(ev.LISTS / "v6_val_non_soft.csv", encoding="utf-8")))
    v6_soft = list(csv.DictReader(open(ev.LISTS / "v6_val_soft.csv", encoding="utf-8")))
    soft_counts = {p.stem: __import__("collections").Counter(s["label"] for s in json.loads(p.read_text(encoding="utf-8"))["shapes"]) for p in ev.SOFT.glob("*.json")}
    non_rows = [{"image_path": ev.V6 / r["image"], "label_path": ev.V6 / r["label"], **r} for r in v6_non]
    soft_rows = [{"image_path": ev.V6 / r["image"], "label_path": ev.V6 / r["label"], **r} for r in v6_soft]
    rows = non_rows + soft_rows
    paths = sorted({str(r["image_path"]) for r in rows})
    model_file = Path(args.model)
    print("loading", model_file, "images", len(paths), flush=True)
    from ultralytics import YOLO
    model = YOLO(str(model_file))
    preds = ev.predict_images(model, [Path(p) for p in paths], params)
    old_map = ev.compute_map(rows, preds, params)
    helmet = ev.match_stats(non_rows, preds, gt_class=1)
    bare = ev.match_stats(non_rows, preds, gt_class=0)
    softhat = ev.soft_hat_eval(soft_rows, preds, soft_counts)
    out = {
      "model": str(model_file), "model_sha256": ev.sha256_file(model_file),
      "eval_params": params, "detection_conf_for_subset_metrics": ev.DET_CONF, "match_iou": ev.MATCH_IOU,
      "old_scene_mAP50": old_map["mAP50"], "old_scene_mAP50_95": old_map["mAP50_95"], "old_scene_per_class": old_map["per_class"],
      "helmet_recall": helmet, "bare_head_recall": bare, "soft_hat": softhat,
      "counts": {"v6_val_images": len(rows), "v6_non_soft_images": len(non_rows), "v6_soft_images": len(soft_rows)},
    }
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    print("saved", out_path)
if __name__ == "__main__":
    main()
