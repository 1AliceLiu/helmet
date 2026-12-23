# 20261222 微调实验独立评测口径（A/B/C 固定）

> 固定日期：2026-12-22（Asia/Hong_Kong），在 A/B 评估前写入。测试清单固定于 `experiments/20261222-085142-finetune-plan-run-001/test_lists/`，哈希见同目录 `manifest.json`。
> 用途：`20261222_微调实验方案.md` 第 7/8 节 A/B/C 统一评估口径；A 组先按本口径评估并锁定，B/C 后续必须使用同一清单、同一推理参数、同一匹配规则和同一报警逻辑，不得单独增删测试数据。

## 1. 固定推理参数

| 参数 | 固定值 |
|---|---|
| imgsz | 960 |
| conf（跑模型原始预测） | 0.001（用于 mAP；与 Ultralytics val 默认一致） |
| iou（NMS） | 0.7 |
| max_det | 300 |
| half / 精度 | False / FP32 |
| agnostic_nms | False |
| device | GPU 2（单卡；执行前核对；B/C 保持相同设备） |
| augment | False |
| 其他 | 默认 NMS，无类别过滤，无 TTA |

子集召回/漏检/报警指标从同一批原始预测（conf≥0.001）中过滤：
- 检测质量匹配阈值：预测 conf≥**0.35**，同类匹配 IoU≥**0.5**；每个预测按 conf 降序贪心匹配未占用同类 GT；GT 不重复匹配。
- 现场报警阈值（复刻生产 `SafetyProbe` 关联逻辑）：`head` 违规框 conf≥**0.5**，框中心落在记录 person 框内；若存在同类/合规 `helmet` 框 conf≥**0.5** 且覆盖该 head 框面积≥**0.5**，则按合规覆盖抑制；无时间状态机（单帧图口径）。

## 2. 固定测试集

| 集合 | 来源/范围 | 规模 | 用途指标 |
|---|---|---:|---|
| `new_test` | `data/helm_finetune_dataset-20261221` train/val/test 固定划分的 test（seed=20261222） | 120 图；head 27 / helmet 378 框 | 新场景 mAP50、mAP50-95（全类） |
| `v6_val` | `data/helm-finetune-v6/images/val`（= v4 val 符号链接；4641 helm valid + 42 soft_hat val），独立保留，不参与 B/C 训练/早停 | 4683 图；head 25,943 / helmet 12,409 框 | 原场景 mAP50、mAP50-95（全类）；其中 4641 非软帽图用于安全帽/裸头子集 |
| `helmet_recall` 子集 | 新数据 test GT class1 + V6 val 非软帽 4641 图 GT class1 | 378 + 12,404 = 12,782 框 | 安全帽召回率（同类匹配） |
| `bare_head_recall` 子集 | V6 val 非软帽 4641 图 GT class0（helm head 类别，按项目约定视为裸头；未逐框人工复核） | 25,868 框 | 裸头召回率 |
| `soft_hat_val` 子集 | V6 val 中 42 张 `soft_*` 图（`soft_hat` 原始 JSON 语义 GT；hat 55 / head 20 / helmet 5） | 42 图；55 个 hat 框 | 软帽误识别为安全帽比例 = 与预测 `helmet` 匹配的 GT hat 框数 / 55；辅助记录软帽判为 head 召回与 miss |
| `dark_test` 子集 | 新数据 test 中 `source_batch=batch_20261215_dark` 或文件名含 `night` | 8 图；27 个 helmet 框 | 暗光环境漏检率 = 1 - 同类安全帽召回率（GT helmet 未匹配同类 helmet 预测的比例） |
| `field_false_alarm` | `data/hard-sample` 平台人工标记为误报的 no_helmet 证据帧（2026-11-05~2026-11-18，23 路摄像头）；使用 `images/` 去 OSD 图与 manifest 记录 person 框 | 163 帧 / 171 person 框 | 现场误报警率（帧口径）= 任一 person 被上述报警逻辑判为 head 违规的帧数 / 163；同时记录 person 口径 |
| `field_missed_alarm` | 现有现场固定视频/事件参考：`VideoInspector/temp2/1001304` 两路视频 + `temp/replay_2676` 一路视频（路径/哈希/事件见 `test_lists/field_video_reference.json`） | 3 视频；1001304 现有 3 条事件（人工快速复核 1 疑似真、2 疑似误报），2676 0 条事件 | 缺少完整逐帧真值标注，`field_missed_alarm_rate` 记为 `null`（待补齐独立现场真值集后按同一报警逻辑运行）；本步不编造数值 |

## 3. 指标定义与验收

1. 新场景 mAP50 / mAP50-95：在 `new_test` 120 图上，使用 Ultralytics `ap_per_class` 同一实现，在 IoU 0.50:0.05:0.95 计算两类（head、helmet）AP 均值；预测 conf≥0.001。
2. 原场景 mAP50 / mAP50-95：同上，在 `v6_val` 4,683 图上计算；不参与 B/C 训练、调参或早停。
3. 安全帽召回率：固定 `helmet_recall` 子集 GT class1 框，预测 conf≥0.35 且同类 IoU≥0.5 匹配为 TP；召回率 = TP / GT 总数。
4. 裸头召回率：固定 `bare_head_recall` 子集 GT class0 框，同上同类匹配；召回率 = TP / GT 总数。
5. 软帽误识别为安全帽比例：42 张软帽 val 图中，GT `hat` 框按 conf 降序贪心、跨类别 IoU≥0.5 一对一匹配到预测框；匹配到 `helmet` 的 GT hat 数 / 55；匹配到 `head` 记正确，未匹配记 miss。
6. 暗光环境漏检率：8 图 `dark_test` GT class1 框，同类 IoU≥0.5、conf≥0.35 匹配；漏检率 = 1 - 召回率。
7. 现场误报警率：163 帧硬误报样本上，按第 1 节报警逻辑复刻；主要报帧口径，附 person 口径。
8. 所有测试集清单固定哈希；A/B/C 不得单独增删。最终结论以本口径独立测试为主；如发现实现问题只允许修正并重跑所有对比组，同时记录更正。

## 4. 固定清单哈希（详见 `test_lists/manifest.json`）

- `new_test.csv`: `977df27c6de050a3096b99a18e81b5d4fad4e258e3c7f3ca7cb1dc282293cab0`
- `dark_test.csv`: `1d5929a3f014d6cc54906514688d49082cafac5d4c57024cd64113ae036e7dea`
- `v6_val_non_soft.csv`: `4b39b03af19e91a46bf2fa163a477cd8172d087f83870367a7e7d46fe7df5d07`
- `v6_val_soft.csv`: `8ba9e9a0ef873ae62dd8bf33f803dc10dd80769cfe49727f7bbd169f2e416cba`
- `field_false_alarm.csv`: `1b36156db2729c4e5fa2a81a71c088abeb2cf923de55362d8ab43f7db5538655`
- `field_video_reference.json`: `f88389d6fcebc69992024cabe03da0f610ad3e94d81fc0eedd627d665f1f97e2`
