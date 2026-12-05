"""soft_hat 半自动标注 pass1: 检测→合并重复框→尺寸过滤→自动判类/挑出待复核。

用法: uv run python utils/prelabel_soft_hat.py
产出: /tmp/opencode/sh_review/decisions.json (待复核清单+自动结果草稿)
      /tmp/opencode/sh_review/sheet_*.jpg   (复核图: 待复核图的整图+编号框)
"""
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path("/home/pzq/projects/helmet")
IMG_DIR = ROOT / "data" / "soft_hat"
OUT = Path("/tmp/opencode/sh_review")
OUT.mkdir(parents=True, exist_ok=True)

CONF = 0.25
MERGE_IOU = 0.4   # 重复框合并阈值
MIN_SIDE = 50     # 小于此边长按背景处理不标注 (对齐用户示例: 只标前景可辨人物)
EXAMPLES = {  # 用户已人工标注的图, 跳过自动生成
    "baseballca_007", "baseballca_008", "beretwoman_024", "pblog000",
    "sense000_1", "sense000_2", "sense000_3", "sense007_1", "sense007_2", "sense007_3",
}

model = YOLO(str(ROOT / "runs/detect/yolo26s_helm_20261029_0656/weights/best.pt"))


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua else 0


def merge(boxes):
    """贪心合并高度重叠框, 取并集。boxes: [x1,y1,x2,y2]"""
    boxes = sorted(boxes, key=lambda b: -(b[2]-b[0])*(b[3]-b[1]))
    out = []
    for b in boxes:
        for i, o in enumerate(out):
            if iou(b, o) >= MERGE_IOU:
                out[i] = [min(b[0],o[0]), min(b[1],o[1]), max(b[2],o[2]), max(b[3],o[3])]
                break
        else:
            out.append(list(b))
    return out


auto, review, zero = {}, {}, {}
for p in sorted(IMG_DIR.iterdir()):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    if p.stem in EXAMPLES:
        continue
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    r = model.predict(img, conf=CONF, verbose=False)[0]
    raw = [b[:4].tolist() for b in r.boxes.data.cpu().numpy()] if len(r.boxes) else []
    boxes = [b for b in merge(raw) if min(b[2]-b[0], b[3]-b[1]) >= MIN_SIDE]
    h, w = img.shape[:2]
    if len(boxes) == 0:
        zero[p.name] = [w, h]
    elif len(boxes) == 1 and p.stem.startswith("sense"):
        # sense* 均为针织帽商品图, 主题先验=hat
        auto[p.name] = [[*boxes[0]], "hat"]
    else:
        review[p.name] = [[b, ""] for b in boxes]

# 复核 sheet: 每个待判框裁成 160px 大图, 32 个/页, 全局编号 (putText 不支持中文,用tags.txt映射)
items = []
for name, bs in review.items():
    img = cv2.imdecode(np.fromfile(str(IMG_DIR / name), dtype=np.uint8), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    for bi, (b, _) in enumerate(bs):
        x1, y1, x2, y2 = [int(v) for v in b]
        pw, ph = int((x2-x1)*0.4), int((y2-y1)*0.4)
        c = img[max(0,y1-ph):min(H,y2+ph), max(0,x1-pw):min(W,x2+pw)]
        c = cv2.resize(c, (160, 160), interpolation=cv2.INTER_AREA)
        items.append((len(items), name, bi, c))
COLS, ROWN = 8, 4
(OUT / "tags.txt").write_text("\n".join(f"{i:03d} {name}#{bi}" for i, name, bi, _ in items), encoding="utf-8")
for si in range(0, len(items), COLS*ROWN):
    chunk = items[si:si+COLS*ROWN]
    rows = [chunk[i:i+COLS] for i in range(0, len(chunk), COLS)]
    sheet = np.full((len(rows)*(160+22), COLS*164+20, 3), 40, np.uint8)
    for ri, row in enumerate(rows):
        for ci, (gid, name, bi, c) in enumerate(row):
            y0, x0 = 20+ri*(160+22), 10+ci*164
            sheet[y0:y0+160, x0:x0+160] = c
            cv2.putText(sheet, f"{gid:03d}", (x0+2, y0+178), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    (OUT / f"crop_{si//(COLS*ROWN)}.jpg").write_bytes(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
print(f"待判框总数: {len(items)}, crop sheet: {(len(items)+COLS*ROWN-1)//(COLS*ROWN)} 张")

# zero 图 sheet: 整图网格, 供人工补框/确认留空
names = sorted(zero)
for si in range(0, len(names), 6):
    group = names[si:si+6]
    rows = [group[i:i+2] for i in range(0, len(group), 2)]
    sheet = np.full((len(rows)*400 + 30*(len(rows)+1), 1090, 3), 40, np.uint8)
    for ri, row in enumerate(rows):
        for ci, name in enumerate(row):
            img = cv2.imdecode(np.fromfile(str(IMG_DIR/name), dtype=np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            s = min(380/h, 500/w)
            small = cv2.resize(img, (int(w*s), int(h*s)))
            y0, x0 = 30+ri*(400+30), 30+ci*530
            sheet[y0:y0+small.shape[0], x0:x0+small.shape[1]] = small
            cv2.putText(sheet, f"Z{si+ri*2+ci}", (x0+2, y0-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    (OUT / f"zero_{si//6}.jpg").write_bytes(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
(OUT / "zero_tags.txt").write_text("\n".join(f"Z{i} {n}" for i, n in enumerate(names)), encoding="utf-8")

# decisions: 人工只改这里, 然后跑 pass2
draft = {
    "_instructions": "review 里每框的类别填 hat/head/helmet/skip; auto 可整条移入 review 改判; zero 补框(像素xyxy)或删除",
    "auto": {k: v[0] for k, v in auto.items()},
    "review": {k: [b for b, _ in v] for k, v in review.items()},
    "review_labels": {k: [""] * len(v) for k, v in review.items()},
    "zero": zero,
    "zero_add": {},
}
(OUT / "decisions.json").write_text(json.dumps(draft, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"auto(单框→hat): {len(auto)}, review(多框待判): {len(review)}图/{sum(len(v) for v in review.values())}框, zero: {len(zero)} {list(zero)}")

