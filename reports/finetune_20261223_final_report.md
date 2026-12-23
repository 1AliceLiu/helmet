# 20261223 微调对比实验最终报告（A/B/C 统一独立测试）

- 报告日期：2026-12-23（Asia/Hong_Kong）
- 方案：`20261222_微调实验方案.md` 第 7/8 节
- 数据：`data/helm_finetune_dataset-20261221/` 当前 B/C 重新划分数据；A/B/C 使用当前 B、C 数据集训练/基线权重
- 固定评测口径：`experiments/final_eval_20261223/protocol.md`；固定测试清单：`experiments/final_eval_20261223/test_lists/`；评估脚本：`utils/eval_final_20261223.py`

## 1. 最终对比表

所有模型使用相同的独立测试清单、推理参数、匹配规则和报警逻辑。注意：本表 B/C 为当前重划分后的基线微调 run（`...B_20261222_1601` / `...C_20261222_1610`），不含 LR 消融 runs。

| 评价指标 | A 原模型 | B 仅新数据 | C 混合数据 |
|---|---:|---:|---:|
| 新场景 mAP50-95 ↑ | 0.13771 | 0.07109 | 0.10693 |
| 原场景 mAP50-95 ↑ | 0.63847 | 0.52690 | 0.59667 |
| 安全帽召回率 ↑ | 0.90068 | 0.82195 | 0.84099 |
| 裸头召回率 ↑ | 0.90366 | 0.74610 | 0.89976 |
| 软帽误识别为安全帽比例 ↓ | 0.01818 | 0.10909 | 0.03636 |
| 暗光环境漏检率 ↓ | 0.79897 | 0.95361 | 0.92268 |
| 现场误报警率 ↓ | 0.47853 | 0.00000 | 0.04294 |
| 现场漏报警率 ↓ | 未计算（null） | 未计算（null） | 未计算（null） |

辅助明细：

| 指标 | A | B | C |
|---|---:|---:|---:|
| 新场景 mAP50 | 0.42229 | 0.26108 | 0.33807 |
| 原场景 mAP50 | 0.97244 | 0.94646 | 0.96635 |
| 安全帽召回匹配/总数 | 12252/13603 | 11181/13603 | 11440/13603 |
| 裸头召回匹配/总数 | 23376/25868 | 19300/25868 | 23275/25868 |
| 新场景安全帽召回 | 0.33862 | 0.16430 | 0.15930 |
| 新场景 head 召回（辅助） | 0.40873 | 0.01722 | 0.15385 |
| 软帽判为 helmet / 55 | 1/55 | 6/55 | 2/55 |
| 暗光漏检（全部框）/ 194 | 155/194 | 185/194 | 179/194 |
| 现场误报帧 / 163 | 78/163 | 0/163 | 7/163 |

## 2. 补充记录

| 实验组 | Run ID | 实际训练数据（图/框） | 实际 epochs / 总步数 | 权重路径 | 结论 |
|---|---|---|---|---|---|
| A 组 | 不训练（基线权重） | — | 0 / 0 | `runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt` | 基准；本次统一测试下新场景/旧场景/召回/软帽/暗光均优于 B/C |
| B 组 | `yolo26s_helm_finetune_B_20261222_1601` | 835 图 / 2,845 框（head 170 / helmet 2,675；当前 B train） | 40 epochs 早停（best epoch 25）/ 547 优化步；配置目标 100 epochs | `runs/detect/yolo26s_helm_finetune_B_20261222_1601/weights/best.pt` | 新场景 mAP50-95 0.07109（低于 A 0.13771 和 C 0.10693）；旧场景 0.52690、裸头召回 0.74610、软帽误判 10.91%、暗光漏检 95.36% 均明显恶化；现场误报 0/163（需结合漏报看待） |
| C 组 | `yolo26s_helm_finetune_C_20261222_1610` | 1,606 图 / 5,009 框（head 926 / helmet 4,083；当前 C train） | 25 epochs 早停（best epoch 10）/ 650 优化步；配置目标 53 epochs（B/C 步数对齐） | `runs/detect/yolo26s_helm_finetune_C_20261222_1610/weights/best.pt` | 较 B 改善旧场景（0.59667）、裸头（0.89976）、软帽（3.64%）和新场景（0.10693），但新场景/暗光仍低于 A；现场误报 4.29% |

## 3. 统一评测配置（测试前固定并在 A/B/C 完全相同）

- **固定测试清单/版本**：`experiments/final_eval_20261223/test_lists/manifest.json`（评估前生成；A/B/C 评估脚本只读同一清单）：
  - 新场景 `common_test`：449 图，head 871 / helmet 1,199 框（2,070 框；`data/helm_finetune_dataset-20261221/common_test`，来自 helmet.v1i.yolo26/test 的两类映射）；
  - 原场景 V6 val：4,683 图（非软帽 4,641 + soft_hat val 42），head 25,943 / helmet 12,409 框；独立保留，不参与 B/C 训练/早停；
  - 安全帽召回子集：common_test class1 1,199 + V6 非软帽 class1 12,404 = 13,603 框；
  - 裸头召回子集：V6 非软帽 class0 = 25,868 框；
  - 软帽子集：42 张 soft_hat val，JSON 语义 GT hat 55 框；跨类别匹配到 helmet 的比例；
  - 暗光子集：common_test 中 mean RGB 亮度 <0.30 的 47 图（head 84 / helmet 110，共 194 框）；漏检率 = 1 - 全部 GT 框同类召回率；
  - 现场误报警率：`data/hard-sample` 163 帧 / 171 person 框，按固定报警逻辑判任一 person 违规的帧/163；
  - 现场漏报警率：`test_lists/field_video_reference.json` 固定参考视频/事件，无完整逐帧真值标注，记 `null`（未计算，不编造）。
- **推理参数**：`imgsz=960, conf=0.001, iou=0.7, max_det=300, half=False, agnostic_nms=False, device=2`。
- **子集匹配**：预测 `conf>=0.35`，同类 IoU>=0.5，按 conf 降序贪心一对一匹配；软帽比例用跨类别 IoU>=0.5 匹配。
- **报警逻辑**：复刻生产 `SafetyProbe`：`head` 框 `conf>=0.5` 且中心在记录 person 框内；若存在 `helmet` 框 `conf>=0.5` 且覆盖该 head 框面积>=0.5 则抑制；单帧口径。
- **固定清单哈希**：
  - `common_test.csv`: `e53d0ce9bcf24aab268631acf35ae89bdb9a31d4ac9dd92a4ef3c6da25af5483`
  - `dark_test.csv`: `e9f618bf5f4dd1c2948621cef45881f59396f687e5f862ee61782352d58f8eeb`
  - `field_false_alarm.csv`: `1b36156db2729c4e5fa2a81a71c088abeb2cf923de55362d8ab43f7db5538655`
  - `field_video_reference.json`: `f88389d6fcebc69992024cabe03da0f610ad3e94d81fc0eedd627d665f1f97e2`
  - `v6_val_non_soft.csv`: `4b39b03af19e91a46bf2fa163a477cd8172d087f83870367a7e7d46fe7df5d07`
  - `v6_val_soft.csv`: `8ba9e9a0ef873ae62dd8bf33f803dc10dd80769cfe49727f7bbd169f2e416cba`

## 4. 训练与证据记录

- A 基线：1107 权重；原训练 `epochs=100, device=1,2`，实际早停 21 epochs；本报告直接作为 A 组基线评估。
- B/C 当前 run：与方案相同初始化（1107 best.pt）、AdamW、lr0=1e-4、lrf=0.01、freeze=10、batch=32、imgsz=960、patience=15、warmup_epochs=1、close_mosaic=3、seed=0、deterministic=True、workers=4、cache=True、device=[2]；B 配置 epochs=100，C 配置 epochs=53（`round(100×27/51)`，DataLoader 27/51 batches/epoch，accumulate=2）。
- 实际早停：B 40 epochs / 547 优化步（best epoch 25）；C 25 epochs / 650 优化步（best epoch 10）；早停导致实际步数不一致，已记录；配置步数口径约 B 1,357 / C 1,364。
- 结果 JSON：`experiments/final_eval_20261223/eval_A.json`、`eval_B.json`、`eval_C.json`；日志 `logs/2026-12-23/final-eval-{A,B,C}-001.log`；训练记录 `experiments/20261222-085142-finetune-plan-run-004/`（B）、`run-005/`（C）。
- 复现评估命令：`.venv/bin/python -u utils/eval_final_20261223.py --model <weights/best.pt> --out <eval_X.json> --device 2`。

## 5. 结论与限制

- 在本次固定的独立 `common_test` 上，A 基线在**新场景 mAP50-95、原场景 mAP50-95、安全帽召回、裸头召回、软帽误判、暗光漏检**等指标均优于当前 B/C；B/C 微调没有在这一外部独立测试集上带来净提升，反而均低于 A。
- C 相比 B 在旧场景、裸头召回、新场景 mAP、软帽误判上均更好，说明 V6 旧数据回放缓解了 B 的部分退化；但 C 仍未恢复到 A 的新场景/暗光水平。
- B 的现场误报 0/163 与 head 召回/旧裸头召回明显下降同时出现，可能是 head 检出减少导致少报警，不能单独解读为现场更安全；现场漏报警率未计算。
- 所有模型在 `common_test` 上绝对 mAP 均较低（A 0.13771、B 0.07109、C 0.10693），说明该外部 Roboflow 数据与训练域差异大/标签风格差异明显；结论仅在同一固定口径下做相对比较。
- 限制：现场漏报警率缺完整固定真值事件集；hard-sample 误报集非逐张重新核验 GT；第一批新数据粗框/漏标未重标；LR 消融 runs（run-006/007）另案记录，不在主表；本报告 B/C 不含 LR 消融权重。
