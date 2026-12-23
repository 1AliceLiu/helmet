# 20261222 微调对比实验最终报告（A/B/C 统一独立测试）

- 报告日期：2026-12-22（Asia/Hong_Kong）
- 方案：`20261222_微调实验方案.md`（第 7/8 节）
- 初始权重：`runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt`
- 固定评测口径：`experiments/20261222-085142-finetune-plan-run-001/protocol.md`；固定测试清单：`experiments/20261222-085142-finetune-plan-run-001/test_lists/`

## 1. 最终对比表

所有模型使用相同的独立测试数据与清单、相同推理参数、相同匹配规则和相同报警逻辑；数值越低越好的指标标 ↓。

| 评价指标 | A 原模型 | B 仅新数据 | C 混合数据 |
|---|---:|---:|---:|
| 新场景 mAP50-95 ↑ | 0.33194 | 0.46501 | 0.44648 |
| 原场景 mAP50-95 ↑ | 0.63847 | 0.55319 | 0.58301 |
| 安全帽召回率 ↑ | 0.95228 | 0.89485 | 0.87295 |
| 裸头召回率 ↑ | 0.90366 | 0.71212 | 0.86520 |
| 软帽误识别为安全帽比例 ↓ | 0.01818 | 0.65455 | 0.01818 |
| 暗光环境漏检率 ↓ | 0.07407 | 0.14815 | 0.18519 |
| 现场误报警率 ↓ | 0.47853 | 0.00000 | 0.09816 |
| 现场漏报警率 ↓ | 未计算（null） | 未计算（null） | 未计算（null） |

辅助明细：

| 指标 | A | B | C |
|---|---:|---:|---:|
| 新场景 mAP50 | 0.68151 | 0.85048 | 0.83801 |
| 原场景 mAP50 | 0.97244 | 0.95787 | 0.95577 |
| 安全帽召回匹配/总数 | 12172/12782 | 11438/12782 | 11158/12782 |
| 裸头召回匹配/总数 | 23376/25868 | 18421/25868 | 22381/25868 |
| 软帽判为 helmet / 55 | 1/55 | 36/55 | 1/55 |
| 软帽判为 head / 55 | 49/55 | 1/55 | 47/55 |
| 暗光漏检 / 27 | 2/27 | 4/27 | 5/27 |
| 现场误报帧 / 163 | 78/163 | 0/163 | 16/163 |
| 现场误报 person / 171 | 80/171 | 0/171 | 17/171 |

## 2. 补充记录

| 实验组 | Run ID | 实际训练数据（图/框） | 实际 epochs / 总步数 | 权重路径 | 结论 |
|---|---|---|---|---|---|
| A 组 | 不训练（基线权重） | — | 0 / 0 | `runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt` | 基准 |
| B 组 | `yolo26s_helm_finetune_B_20261222_1027` | 954 图 / 3,187 框（head 214 / helmet 2,973） | 25 epochs 早停（best epoch 10）/ 382 优化步；配置目标 100×15=1,500 步（30 batches/epoch，accumulate=2） | `runs/detect/yolo26s_helm_finetune_B_20261222_1027/weights/best.pt` | 新场景 mAP50-95 提升至 0.46501（+0.13307），但旧场景降至 0.55319（-0.08528）、裸头召回 0.71212、软帽误判安全帽 0.65455、暗光漏检 0.14815；只训新数据明显遗忘旧场景/软帽能力 |
| C 组 | `yolo26s_helm_finetune_C_20261222_1112` | 2,648 图 / 8,382 框（模型类别 head 3,353 / helmet 5,029；语义 helmet 60.0% / bare 22.0% / soft hat 18.0%） | 33 epochs 早停（best epoch 18）/ 1,390 优化步；配置目标 36×42≈1,512 步（83 batches/epoch，accumulate=2，41/42 步交替） | `runs/detect/yolo26s_helm_finetune_C_20261222_1112/weights/best.pt` | 新场景 mAP50-95 0.44648（低于 B 0.46501），旧场景 0.58301（高于 B 0.55319，仍低于 A 0.63847）、裸头召回 0.86520、软帽误判安全帽 0.01818、暗光漏检 0.18519；混合回放显著恢复旧场景/软帽/裸头能力，但新场景提升小于 B |

## 3. 统一评测配置（测试前固定并在 A/B/C 相同）

- **独立测试清单/版本**：`experiments/20261222-085142-finetune-plan-run-001/test_lists/manifest.json`（固定哈希；评估脚本未改动测试清单）：
  - 新数据 test：120 图（head 27 / helmet 378 框）→ 新场景 mAP50 / mAP50-95；
  - V6 val：4,683 图（head 25,943 / helmet 12,409 框；其中非软帽 4,641 图、soft_hat val 42 图）→ 原场景 mAP50 / mAP50-95；
  - 安全帽召回子集：新数据 test + V6 val 非软帽 GT class1 共 12,782 框，匹配 TP/总数；
  - 裸头召回子集：V6 val 非软帽 GT class0 共 25,868 框，匹配 TP/总数；
  - 软帽子集：42 张 soft_hat val 图，JSON 语义 GT hat 55 框；跨类别匹配到 helmet / 55；
  - 暗光子集：新数据 test 中 source_batch=batch_20261215_dark 或文件名含 night，共 8 图 / 27 helmet 框；漏检率 = 1 - 同类召回；
  - 现场误报警率：`data/hard-sample` 163 帧 / 171 person 框（平台人工标记的 no_helmet 误报，clean 图 + manifest person 框）；帧口径为主；
  - 现场漏报警率：需固定完整现场真值事件集；当前测试清单只有 3 路固定参考视频/现有 3 条事件（`test_lists/field_video_reference.json`），无完整逐帧真值标注，故 A/B/C 均记 `null`（未计算，不编造）。
- **推理参数**：`imgsz=960, conf=0.001, iou=0.7, max_det=300, half=False, agnostic_nms=False, device=2`；预测使用 FP32，无 TTA/类别过滤。
- **子集检测匹配**：预测 `conf≥0.35`，同类 IoU≥0.5，按 conf 降序贪心一对一匹配未占用 GT；软帽比例用跨类别 IoU≥0.5 匹配。
- **报警逻辑（现场误报帧口径）**：复刻生产 `head` 违规框 `conf≥0.5` 且中心在记录 person 框内；同类合规 `helmet` 框 `conf≥0.5` 且覆盖 head 框面积≥0.5 则抑制；单帧口径无时序状态机；现场误报 = 任一 person 违规的帧数 / 163。
- **协议/脚本**：`protocol.md`、`utils/eval_finetune_20261222.py`；推理固定设备 GPU2（与训练使用的 device=[2] 一致；B/C 训练 GPU1 占用时统一调整）。

## 4. 训练与步数对齐记录

- 共同初始化：`runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt`；共同超参：`AdamW, lr0=0.0001, lrf=0.01, freeze=10, batch=32, imgsz=960, patience=15, warmup_epochs=1, close_mosaic=3, seed=0, deterministic=True, workers=4, cache=True, device=[2]`。
- 配置口径：B `epochs=100`，DataLoader 30 batches/epoch，accumulate=2，稳态 15 优化步/epoch（配置总目标 1,500 步）；C `epochs=36`（`round(100×15/42)=36`），DataLoader 83 batches/epoch，accumulate=2，名义 42 优化步/epoch（配置总目标约 1,512 步；差 +0.8%）。
- 实际早停差异：B 25 epochs / 382 优化步（best epoch 10，best 时约 157 步）；C 33 epochs / 1,390 优化步（best epoch 18，best 时 768 步）；配置口径步数已尽量对齐，早停导致实际步数不一致已按方案记录，本轮未按实际步数补跑。

## 5. 证据与复现

- 评测结果 JSON：
  - A：`experiments/20261222-085142-finetune-plan-run-001/eval_A.json`（model_sha256 `7955bb180d420b9200bdcedf3b5cdd8d8a72c3f59948052b2682245aad9e99fe`）
  - B：`experiments/20261222-085142-finetune-plan-run-002/eval_B.json`（model_sha256 `f373a436a033277acfb6702095050ae3192a97c97ecdcd670f67f26df61c7ac1`）
  - C：`experiments/20261222-085142-finetune-plan-run-003/eval_C.json`（model_sha256 `5480b8da16e8aa2281583d2aaa536e9149dd7dbd9bf61f2721c101904f194037`）
- 训练记录：`experiments/20261222-085142-finetune-plan-run-002/{config.yaml,summary.json}`、`experiments/20261222-085142-finetune-plan-run-003/{config.yaml,summary.json}`；run 目录 `runs/detect/yolo26s_helm_finetune_B_20261222_1027/`、`runs/detect/yolo26s_helm_finetune_C_20261222_1112/`。
- 日志：`logs/2026-12-22/20261222-085142-finetune-plan-eval-{A,B,C}-001.log`、`logs/2026-12-22/20261222-085142-finetune-plan-train-{B,C}-001.log`。
- 复现评估命令（对每组替换 `--model` 与 `--out`）：
  ```bash
  .venv/bin/python -u utils/eval_finetune_20261222.py --model <weights/best.pt> --out <eval_X.json> --device 2
  ```

## 6. 结论与限制

- 结论：B（仅新数据）显著提升新场景检测（新场景 mAP50-95 0.46501 vs A 0.33194），但旧场景明显退化、软帽几乎全部被误判为安全帽（65.45%）、裸头召回明显下降；C（混合回放）恢复了旧场景、裸头与软帽能力（软帽误判 1.82%、裸头召回 0.86520、原场景 mAP50-95 0.58301），但新场景提升小于 B（0.44648），且暗光漏检与现场误报高于 B；A 仍是旧场景/安全帽召回/现场误报抑制最保守的基线（其现场误报率 47.85% 本身仍高）。
- 限制：现场漏报警率未计算（缺固定完整真值事件集）；现场误报警率基于平台人工标记误报 hard-sample 163 帧（非逐张重新核验 GT，clean 图 OSD 擦除为启发式）；第一批新数据的候选框/粗框与漏标未重标；新数据 head 语义按裸头计入 C 组比例（视觉抽样假设）；B/C 配置步数对齐但早停导致实际步数不同，严格相同实际步数/在相同 best-step 口径下的结论需按方案决定是否补跑；cache=True 有 Ultralytics 非确定性提示。
