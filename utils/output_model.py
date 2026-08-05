from pathlib import Path
from ultralytics import YOLO

script_dir = Path(__file__).parent.parent

model_path = script_dir / "runs" / "detect" / "yolo26s_helm_20260804_0844" / "weights" / "best.pt"
data_path = script_dir / "data" / "helm" / "helm.yaml"

if __name__ == "__main__":
    model = YOLO(model_path)

    model.export(format="onnx", data=data_path)