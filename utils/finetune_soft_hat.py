"""Fine-tune the 2-class helmet model on the soft_hat replay dataset.

Explicitly sets optimizer="AdamW" so Ultralytics does not fall back to
optimizer="auto" (which silently overrides lr0=0.0001 with 0.001667).

Usage:
  .venv/bin/python utils/train_soft_hat.py --self-check
  .venv/bin/python utils/train_soft_hat.py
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
BASE = ROOT / "runs/detect/yolo26s_helm_20261029_0656/weights/best.pt"
DATA = ROOT / "data/helm-finetune-v6/helm.yaml"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--model", default=str(BASE))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--lr0", type=float, default=0.0001)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--freeze", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=960)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    if args.self_check:
        assert args.optimizer == "AdamW" and args.optimizer != "auto"
        assert args.lr0 == 0.0001
        assert args.patience == 15
        assert args.epochs == 100
        assert args.freeze == 10
        assert Path(args.model).exists(), f"missing base model: {args.model}"
        assert Path(args.data).exists(), f"missing data yaml: {args.data}"
        print("self-check ok")
        return

    SETTINGS["tensorboard"] = True
    name = f"yolo26s_helm_soft_hat_{datetime.now():%Y%m%d_%H%M}"

    model = YOLO(args.model)
    model.train(
        data=args.data,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        epochs=args.epochs,
        patience=args.patience,
        freeze=args.freeze,
        imgsz=args.imgsz,
        batch=args.batch,
        device=[1, 2],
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


if __name__ == "__main__":
    main()
