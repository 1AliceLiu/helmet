# 20261229-091041-hard-sample-recheck

> 最后更新：2026-12-29 09:12 HKT

## 1. 当前目标及验收标准

用 A/B/C/D 四个模型（A=`yolo26s_helm_soft_hat_20261107_1606`，B/C/D=`..._finetune_{B,C,D}_lr3e5_*`）重新复核 `helmet/data/hard-sample` 中 `eventTime >= 2026-11-20` 的平台 no_helmet 误报图片，按固定评估口径输出各模型复核结果并对比。验收：给出帧级/person 级结论、模型间一致性与差异、可复现脚本和证据文件。

## 2. 已完成工作及实际改动

- 新增复核脚本 `utils/recheck_hard_sample_20261229.py`（复用 `eval_finetune_20261222` 的推理与报警逻辑）。
- 筛选 hard-sample manifest：128 帧 / 136 person / 24 摄像头（2026-11-20 09:07:12 ~ 2026-12-26 16:02:01），使用 `images/` 去 OSD 图与 manifest person 框。
- 对四个模型的 best.pt 完成推理与复核，输出：
  - `experiments/hard_sample_recheck_20261229/summary.json`
  - `experiments/hard_sample_recheck_20261229/selected_manifest.csv`
  - `experiments/hard_sample_recheck_20261229/frame_results.csv`
  - `experiments/hard_sample_recheck_20261229/person_results.csv`
- 新增对比报告 `reports/hard_sample_recheck_20261229.md`。

## 3. 已验证结论及验证方法、结果、证据路径

- 帧级 ALARM/128（模型仍判 no_helmet，与误报标记不一致）：A 91（71.09%）、B 0（0%）、C 15（11.72%）、D 13（10.16%）。
- person 状态：A violation 97 / helmet 32 / unconfirmed 7；B violation 0 / helmet 60 / unconfirmed 76；C violation 16 / helmet 62 / unconfirmed 58；D violation 14 / helmet 71 / unconfirmed 51。
- 四模型全部 PASS 37/128；全部 ALARM 0；A 单独 ALARM 65，A+C 13，A+D 11，A+C+D 2；B 无任何 ALARM。
- 验证：脚本内每模型逐帧/逐 person 计数与既有 `eval_finetune_20261222.field_false_alarm_eval` 断言一致；A 在既有固定 163 帧清单复跑得到 78/163=0.47853，与 `experiments/final_eval_20261223/eval_A.json` 一致。
- 证据：`logs/2026-12-29/20261229-091041-hard-sample-recheck-eval-001.log`、`logs/2026-12-29/20261229-091041-hard-sample-recheck-validate-old163-001.log`、`experiments/hard_sample_recheck_20261229/`。

## 4. 已排除的错误方向及排除依据

- 未使用 raw/ 带红框图片；沿用既有评测口径使用 clean `images/`。
- 未把 `unconfirmed` 当作模型确认 helmet；B 的 0 告警包含 76/136 unconfirmed。
- 未改动任何数据集、权重或旧固定清单；仅新增复核脚本/分析输出。

## 5. 关键文件和运行状态

- 脚本：`utils/recheck_hard_sample_20261229.py`（可复现命令：`.venv/bin/python utils/recheck_hard_sample_20261229.py --device 2`）。
- 报告：`reports/hard_sample_recheck_20261229.md`；结果目录：`experiments/hard_sample_recheck_20261229/`。
- 模型权重 SHA256 记录在 `summary.json`：A `7955bb18...`、B `34baf414...`、C `e490f138...`、D `99a0e6d4...`。
- 无新增训练/推理进程残留；当前复核已在 device 2 完成。

## 6. 下一步及待决事项

- 如需确认 C/D 仍判 ALARM 的 15/13 帧是否真正违规，需人工逐张复核（或生成叠加图清单）。
- B 的 0 告警需结合漏报/低置信度单独评估，不能单独作为模型更优结论。
- 若后续把 128 帧纳入训练或固定评估集，应按数据管理规范单独划分并记录，不能改写既有冻结清单。
