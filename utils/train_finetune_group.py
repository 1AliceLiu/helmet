"""Train 20261222 fine-tune group B or C with fixed shared hyperparameters.

Base: runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt
B data: data/helm_finetune_dataset-20261221/B/data.yaml
C data: data/helm_finetune_dataset-20261221/C/data.yaml
D data: data/helm_finetune_dataset-20261221/D/data.yaml

Usage:
  .venv/bin/python utils/train_finetune_group.py --group B --epochs 100
  .venv/bin/python utils/train_finetune_group.py --self-check --group D
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["OMP_NUM_THREADS"] = "4"

from ultralytics import YOLO
from ultralytics.utils import SETTINGS

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = ROOT / "runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt"
DATA = {
    "B": ROOT / "data/helm_finetune_dataset-20261221/B/data.yaml",
    "C": ROOT / "data/helm_finetune_dataset-20261221/C/data.yaml",
    "D": ROOT / "data/helm_finetune_dataset-20261221/D/data.yaml",
}
DEVICE = [2]  # GPU 2 checked available; keep B/C identical per plan


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["B", "C", "D"], required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr0", type=float, default=0.0001)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--name", default=None)
    ap.add_argument("--self-check", action="store_true")
    return ap.parse_args(argv)


def validate(group: str) -> None:
    assert BASE_MODEL.exists(), f"missing base model: {BASE_MODEL}"
    assert DATA[group].exists(), f"missing data yaml: {DATA[group]}"
    text = DATA[group].read_text(encoding="utf-8")
    assert "nc: 2" in text and "names: ['head', 'helmet']" in text
    assert "train: train/images" in text and "val: val/images" in text
    assert "test: test/images" in text
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            assert (DATA[group].parent / split / kind).is_dir(), (group, split, kind)


def main():
    args = parse_args()
    validate(args.group)
    if args.self_check:
        print("self-check ok:", args.group, DATA[args.group])
        return
    SETTINGS["tensorboard"] = True
    name = args.name or f"yolo26s_helm_finetune_{args.group}_{datetime.now():%Y%m%d_%H%M}"
    model = YOLO(str(BASE_MODEL))

    def count_optimizer_steps(trainer):
        trainer._opt_steps = getattr(trainer, "_opt_steps", 0)
        orig = trainer.optimizer_step

        def wrapped(*a, **k):
            trainer._opt_steps += 1
            return orig(*a, **k)

        trainer.optimizer_step = wrapped
        print(f"TRAIN_LOADER_BATCHES_PER_EPOCH {len(trainer.train_loader)} ACCUMULATE {getattr(trainer, 'accumulate', None)}", flush=True)

    def report_steps(trainer):
        print(f"OPTIMIZER_STEPS_TOTAL {getattr(trainer, '_opt_steps', 0)} EPOCH {trainer.epoch + 1}", flush=True)

    model.add_callback("on_train_start", count_optimizer_steps)
    model.add_callback("on_fit_epoch_end", report_steps)
    model.train(
        data=str(DATA[args.group]),
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=args.lrf,
        epochs=args.epochs,
        patience=args.patience,
        freeze=10,
        batch=32,
        imgsz=960,
        device=DEVICE,
        workers=4,
        warmup_epochs=1,
        close_mosaic=3,
        cache=True,
        seed=0,
        deterministic=True,
        plots=True,
        project=str(ROOT / "runs/detect"),
        name=name,
        exist_ok=False,
    )
    print("SAVE_DIR", model.trainer.save_dir, flush=True)


if __name__ == "__main__":
    main()
