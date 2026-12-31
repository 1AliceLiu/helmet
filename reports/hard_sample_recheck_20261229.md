# 2026-11-20 起 no_helmet 误报 hard-sample 四模型复核对比

- 日期：2026-12-29（Asia/Hong_Kong）
- 数据：`data/hard-sample/manifest.csv` 中 `eventTime >= 2026-11-20 00:00:00`
  - 128 帧 / 136 个 person 框 / 24 路摄像头
  - 时间范围：2026-11-20 09:07:12 ~ 2026-12-26 16:02:01
  - 使用 `images/` 去 OSD 整帧和 manifest 记录的 person 框；全部平台人工标记的 `no_helmet` 误报
- 固定口径：`experiments/final_eval_20261223/protocol.md`
  - 推理：imgsz=960, conf=0.001, iou=0.7, max_det=300, half=False, device=2
  - 报警：`head` conf>=0.5 且中心在 person 框内；若有 `helmet` conf>=0.5 覆盖该 head 框面积>=0.5 则抑制
  - 帧复核结论：`ALARM` = 任一 person 仍被判 no_helmet（模型与误报标记不一致）；`PASS` = 无 person 被判违规（与误报标记一致）
  - 复核脚本：`utils/recheck_hard_sample_20261229.py`
- 模型：
  - A `runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt`
  - B `runs/detect/yolo26s_helm_finetune_B_lr3e5_20261223_0842/weights/best.pt`
  - C `runs/detect/yolo26s_helm_finetune_C_lr3e5_20261223_0900/weights/best.pt`
  - D `runs/detect/yolo26s_helm_finetune_D_lr3e5_20261223_1754/weights/best.pt`

## 复核结果

| 模型 | 帧 ALARM（仍触发 no_helmet） | 帧 PASS | 帧误报复核不一致率 | person 违规 | person 确认 helmet | person 未确认 |
|---|---:|---:|---:|---:|---:|---:|
| A | 91/128 | 37 | 71.09% | 97/136 | 32/136 | 7/136 |
| B | 0/128 | 128 | 0.00% | 0/136 | 60/136 | 76/136 |
| C | 15/128 | 113 | 11.72% | 16/136 | 62/136 | 58/136 |
| D | 13/128 | 115 | 10.16% | 14/136 | 71/136 | 51/136 |

person 状态说明：
- `violation`：head>=0.5 且中心在 person 框内，未被 helmet 覆盖 → 模型仍判违规。
- `suppressed_by_helmet`：存在 head 候选但被 helmet 覆盖抑制；四个模型均为 0。
- `helmet`：无违规 head 候选，且 person 框内有 helmet>=0.5 检测 → 模型确认合规。
- `unconfirmed`：既未判违规也未确认 helmet，可能是漏检/低置信度，不能当作“确认安全帽”。

## 模型一致性与分歧

| 指标 | 结果 |
|---|---:|
| 四模型全部 PASS | 37/128 |
| 四模型全部 ALARM | 0/128 |
| 模型结论不一致（mixed） | 91/128 |
| A 单独 ALARM | 65 |
| A+C ALARM | 13 |
| A+D ALARM | 11 |
| A+C+D ALARM | 2 |
| 含 B 的 ALARM 组合 | 0（B 从未判违规） |

帧级两两一致率：

| 模型对 | 一致帧 | 一致率 |
|---|---:|---:|
| A-B | 37/128 | 28.91% |
| A-C | 52/128 | 40.63% |
| A-D | 50/128 | 39.06% |
| B-C | 113/128 | 88.28% |
| B-D | 115/128 | 89.84% |
| C-D | 104/128 | 81.25% |

C 与 D 仍判 ALARM 的帧：

- C（15 帧 id）：`53203, 53204, 58700, 59557, 62439, 63210, 66971, 68434, 68564, 68613, 70606, 70681, 73481, 75295, 76782`
- D（13 帧 id）：`53130, 53169, 53204, 53213, 53243, 53376, 53381, 53382, 53481, 58742, 62739, 66949, 76782`
- C/D 共同 ALARM：`53204, 76782`

## 结论与限制

- A 对这 128 帧新误报仍有 71.09% 帧级“再次判违规”，显著高于 B/C/D；A 的 person 确认 helmet 仅 32/136，绝大多数 person 被直接判 violation。
- B 帧级 0 告警不能直接解读为复核最准确：136 个 person 中 76 个是 `unconfirmed`（仅 60 个确认 helmet），与既有最终评估中 B 的 head/裸头召回偏低一致，可能是漏检导致少报警。
- C/D 仍判违规比例分别为 11.72% / 10.16%，明显低于 A；D 的 helmet 确认 person 最多（71/136），C 为 62/136。C 与 D 在 104/128 帧一致，主要分歧是 C 单独判 13 帧、D 单独判 11 帧。
- 口径与验证：脚本内置逐帧/逐 person 结果与 `eval_finetune_20261222.field_false_alarm_eval` 断言一致；另用 A 在既有固定 163 帧清单复跑，得到 `78/163 = 0.47853`，与 `experiments/final_eval_20261223/eval_A.json` 完全一致。

产物：
- `experiments/hard_sample_recheck_20261229/summary.json`
- `experiments/hard_sample_recheck_20261229/selected_manifest.csv`
- `experiments/hard_sample_recheck_20261229/frame_results.csv`
- `experiments/hard_sample_recheck_20261229/person_results.csv`
- 运行日志：`logs/2026-12-29/20261229-091041-hard-sample-recheck-eval-001.log`、`...validate-old163-001.log`
- 复现：`.venv/bin/python utils/recheck_hard_sample_20261229.py --device 2`

限制：这些图片是平台人工标记的误报，不是逐张人工重新核验的 GT；person 框使用平台记录框；`unconfirmed` 不能当作模型确认合规；本结果不能替代对 128 帧的逐张人工复核。
