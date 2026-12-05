# yoloCons/train.py
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["OMP_NUM_THREADS"] = "4"

from datetime import datetime
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

def main():
    SETTINGS["tensorboard"] = True

    current_time = datetime.now().strftime("%Y%m%d_%H%M")
    run_name = f"yolo26s_helm_{current_time}"

    model = YOLO("yolo26s.pt")
    model.train(
        data="data/helm-data-aug/helm.yaml",
        epochs=100,
        patience=15,
        imgsz=960,
        batch=64,
        device=[1, 2],
        name=run_name,
        workers=4,
    )

if __name__ == "__main__":
    main()