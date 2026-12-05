"""为 data/soft_hat 生成 3 类 YOLO 标注（非安全帽补充数据）。

类别 id 保持与 helm-data-aug 一致并追加新类: 0=head 1=helmet 2=非安全帽
所以 helm-data-aug 的旧标签可直接混用, 无需改标。

规则:
  soft_hat 全部是按软帽主题(棒球帽/针织帽/贝雷帽/遮阳帽/鸭舌帽...)爬取的图,
  用 2 类模型 yolo26s_helm_20261029 检出 head/helmet 头区框, 一律标为 2=非安全帽。
  模型在这类图上会把软帽误判成 helmet(见 sense* 实测 58/60), 所以不能用模型
  的 head/helmet 类别做映射, 必须用"主题先验 + 头区框"。

复核网: 同时输出 _review/<stem>.jpg 画框图 + 终端打印 0 检出清单,
个别背景里真戴安全帽的图在复核时人工纠正。

用法: uv run python utils/label_soft_hat.py
"""
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "soft_hat"
LABEL_DIR = IMG_DIR / "labels"
REVIEW_DIR = IMG_DIR / "_review"
CONF = 0.25

model = YOLO(str(ROOT / "runs/detect/yolo26s_helm_20261029_0656/weights/best.pt"))

LABEL_DIR.mkdir(exist_ok=True)
REVIEW_DIR.mkdir(exist_ok=True)

images = sorted(
    p for p in IMG_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
print(f"图片数: {len(images)}")

zero_det, total_boxes = [], 0
for p in images:
    # np.fromfile+imdecode 绕开中文路径 (与 ppeVest 同法)
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        zero_det.append(f"{p.name} (读取失败)")
        continue
    r = model.predict(img, conf=CONF, verbose=False)[0]
    h0, w0 = r.orig_shape  # ultralytics 返回 (高, 宽)
    lines = []
    for b in r.boxes.data.cpu().numpy():
        x1, y1, x2, y2 = b[:4]
        cx, cy = (x1 + x2) / 2 / w0, (y1 + y2) / 2 / h0
        bw, bh = (x2 - x1) / w0, (y2 - y1) / h0
        lines.append(f"2 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    (LABEL_DIR / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    total_boxes += len(lines)
    if not lines:
        zero_det.append(p.name)
    annotated = r.plot()
    cv2.imencode(".jpg", annotated)[1].tofile(str(REVIEW_DIR / p.name))

print(f"生成框: {total_boxes}, 平均每图 {total_boxes/len(images):.1f} 个")
print(f"0 检出 ({len(zero_det)}): {zero_det}")
