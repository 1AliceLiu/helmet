# 20261223 最终独立评测口径（A/B/C 固定）

本口径在 A/B/C 最终评估前写入，测试清单固定于 `experiments/final_eval_20261223/test_lists/`，哈希见 `test_lists/manifest.json`。A/B/C 必须使用相同清单、推理参数、匹配规则和报警逻辑，不得单独增删测试数据。

## 推理参数
- `imgsz=960, conf=0.001, iou=0.7, max_det=300, half=False, agnostic_nms=False, device=2`（FP32，无 TTA/类别过滤）。
- 子集检测指标从原始预测过滤：预测 `conf>=0.35`，同类匹配 `IoU>=0.5`，按 conf 降序贪心一对一匹配未占用同类 GT。
- 现场报警逻辑（复刻生产 `SafetyProbe` 关联）：`head` 违规框 `conf>=0.5` 且中心落在记录 person 框内；同类合规 `helmet` 框 `conf>=0.5` 且覆盖 head 框面积 `>=0.5` 则抑制；单帧口径。

## 固定测试集
| 集合 | 来源/定义 | 规模 | 指标 |
|---|---|---:|---|
| `common_test` | `data/helm_finetune_dataset-20261221/common_test/`（B/C 共享独立测试集；来自 helmet.v1i.yolo26/test 的 449 张） | 449 图；head 871 / helmet 1,199（2,070 框） | 新场景 mAP50 / mAP50-95（全类） |
| `v6_val` | `data/helm-finetune-v6/images/val`（V6 val 独立保留；4641 非软帽 + 42 soft_hat val） | 4,683 图；head 25,943 / helmet 12,409（38,352 框） | 原场景 mAP50 / mAP50-95（全类）；非软帽用于安全帽/裸头子集 |
| 安全帽召回子集 | `common_test` GT class1 + V6 val 非软帽 GT class1 | 1,199 + 12,404 = 13,603 框 | 同类 IoU>=0.5、conf>=0.35 召回率 |
| 裸头召回子集 | V6 val 非软帽 GT class0（helm head，按项目约定视为裸头） | 25,868 框 | 同类召回率 |
| 软帽子集 | V6 val 42 张 `soft_*` 图，`soft_hat` JSON 语义 GT（hat 55 / head 20 / helmet 5） | 55 个 hat 框 | 跨类别 IoU>=0.5 匹配到预测 helmet 的比例；附判为 head 召回/miss |
| 暗光子集 | `common_test` 中图片缩略图平均 RGB 亮度 `<0.30`（固定阈值，评估前冻结） | 47 图；head 84 / helmet 110（194 框） | 暗光漏检率 = 1 - 全部 GT 框同类召回率（同类 IoU>=0.5、conf>=0.35）；附 head/helmet 细分 |
| 现场误报警率 | `data/hard-sample` 平台人工标记误报的 no_helmet 证据帧，使用 clean 图与 manifest 记录 person 框 | 163 帧 / 171 person 框 | 任一 person 被上述报警逻辑判为 head 违规的帧数 / 163；附 person 口径 |
| 现场漏报警率 | 固定现场视频/事件参考见 `test_lists/field_video_reference.json`（1001304 两路 + 2676 一路） | 无完整逐帧真值标注 | 记 `null`（未计算，不编造） |

## 固定清单哈希（详见 `test_lists/manifest.json`）
- `common_test.csv`: `e53d0ce9bcf24aab268631acf35ae89bdb9a31d4ac9dd92a4ef3c6da25af5483`
- `dark_test.csv`: `e9f618bf5f4dd1c2948621cef45881f59396f687e5f862ee61782352d58f8eeb`
- `v6_val_non_soft.csv`: `4b39b03af19e91a46bf2fa163a477cd8172d087f83870367a7e7d46fe7df5d07`
- `v6_val_soft.csv`: `8ba9e9a0ef873ae62dd8bf33f803dc10dd80769cfe49727f7bbd169f2e416cba`
- `field_false_alarm.csv`: `1b36156db2729c4e5fa2a81a71c088abeb2cf923de55362d8ab43f7db5538655`
- `field_video_reference.json`: `f88389d6fcebc69992024cabe03da0f610ad3e94d81fc0eedd627d665f1f97e2`

## 评估模型
- A：`runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt`
- B：`runs/detect/yolo26s_helm_finetune_B_20261222_1601/weights/best.pt`（当前 B 组基线 run）
- C：`runs/detect/yolo26s_helm_finetune_C_20261222_1610/weights/best.pt`（当前 C 组基线 run）
- LR 消融 runs（run-006/007）另案记录，不替代 A/B/C 主表。
