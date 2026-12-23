# 20261222-085142-finetune-plan

> 最后更新：2026-12-22 16:30 HKT

## 1. 当前目标及验收标准

按 `20261222_微调实验方案.md` 执行顺序第 5、6 步，在当前重划分后的 `data/helm_finetune_dataset-20261221/{B,C}` 数据集上分别完成 B、C 组微调实验，并记录 run ID、实际参数、实际优化步数、权重和日志。第 7 步（统一独立测试评估）本轮未执行。

## 2. 已完成工作及实际改动

- 使用当前 `data/helm_finetune_dataset-20261221/B/data.yaml`（train 835 / val 358，框 train head170/helmet2675，val head98/helmet1069）训练 B 组：run ID `yolo26s_helm_finetune_B_20261222_1601`。
  - 基础参数与方案一致：1107 `best.pt` 初始化，AdamW、lr0=0.0001、lrf=0.01、freeze=10、batch=32、imgsz=960、patience=15、warmup_epochs=1、close_mosaic=3、seed=0、deterministic=True、workers=4、cache=True、device=[2]。
  - 配置 epochs=100；实际早停于 40 epochs（best epoch 25），优化步数 547；best val precision 0.83169 / recall 0.85284 / mAP50 0.87015 / mAP50-95 0.51073。
  - 记录：`experiments/20261222-085142-finetune-plan-run-004/{config.yaml,summary.json}`；权重 `runs/detect/yolo26s_helm_finetune_B_20261222_1601/weights/best.pt`；日志 `logs/2026-12-22/20261222-085142-finetune-plan-train-B-002.log`。
- 使用当前 `data/helm_finetune_dataset-20261221/C/data.yaml`（train 1606 / val 689，框 train head926/helmet4083，val head833/helmet1663）训练 C 组：run ID `yolo26s_helm_finetune_C_20261222_1610`。
  - 同 B 组全部超参数及 `device=[2]`；按方案第 4 节，B DataLoader 27 batches/epoch、C 51 batches/epoch（accumulate=2），`epochs_C = round(100 × 27 / 51) = 53`。
  - 配置 epochs=53；实际早停于 25 epochs（best epoch 10），优化步数 650；best val precision 0.84411 / recall 0.86635 / mAP50 0.89490 / mAP50-95 0.57681。
  - 记录：`experiments/20261222-085142-finetune-plan-run-005/{config.yaml,summary.json}`；权重 `runs/detect/yolo26s_helm_finetune_C_20261222_1610/weights/best.pt`；日志 `logs/2026-12-22/20261222-085142-finetune-plan-train-C-002.log`。
- 更新 `experiments/index.csv`（追加 run-004/run-005）与 `data/helm_finetune_dataset-20261221/README.md`（第 9 节最近微调记录）。

## 3. 已验证结论及验证方法、结果、证据路径

- 训练前 `utils/train_finetune_group.py --self-check --group B/C` 均通过；训练进程退出码 0，best.pt/last.pt 已生成。
- B：`results.csv` 40 行，EarlyStopping best epoch 25，回调统计 `OPTIMIZER_STEPS_TOTAL 547`；best.pt 存在。
- C：`results.csv` 25 行，EarlyStopping best epoch 10，回调统计 `OPTIMIZER_STEPS_TOTAL 650`；best.pt 存在。
- 证据路径：`experiments/20261222-085142-finetune-plan-run-004/`、`experiments/20261222-085142-finetune-plan-run-005/`、`logs/2026-12-22/20261222-085142-finetune-plan-train-{B,C}-002.log`、`runs/detect/yolo26s_helm_finetune_B_20261222_1601/`、`runs/detect/yolo26s_helm_finetune_C_20261222_1610/`。
- 步数对齐记录：配置口径 B 约 1,357 / C 约 1,364 优化步（差约 0.5%）；实际因早停 B 547 步（40 epochs）/ C 650 步（25 epochs），已按方案记录差异。

## 4. 已排除的错误方向及排除依据

- 未直接用旧的 `B/previous`、`C/previous` 数据训练；本次按当前 `B/data.yaml`、`C/data.yaml` 执行。
- 未在独立 `common_test` 上评估/调参（第 7 步未执行，避免测试集参与选择）。
- 未修改原始 `images/`、`labels/` 或数据 YAML；训练仅写 run 目录和实验记录。

## 5. 关键文件和运行状态

- 当前数据集说明：`data/helm_finetune_dataset-20261221/README.md`。
- 新训练：`runs/detect/yolo26s_helm_finetune_B_20261222_1601/`、`runs/detect/yolo26s_helm_finetune_C_20261222_1610/`（best/last 权重存在）。
- 新实验记录：`experiments/20261222-085142-finetune-plan-run-004/`（B）、`...-run-005/`（C）；索引 `experiments/index.csv`。
- 日志：`logs/2026-12-22/20261222-085142-finetune-plan-train-{B,C}-002.log` 及 `.meta`。
- 当前无运行中训练任务。

## 6. 下一步及待决事项

- 第 7 步（未执行）：如需按最终方案比较，应在 `common_test` 上使用固定口径统一评估 A/B/C（新权重为上述 1601/1610 runs），并生成/更新最终报告。
- 早停实际步数差异 B=547 / C=650，配置口径已对齐（约 1,357 vs 1,364）；若需严格相同实际步数口径，可另行补跑并记录。
- 旧 `experiments/run-002/003` 和旧 `reports/finetune_20261222_final_report` 对应上一版已不在磁盘的旧 runs/旧划分，不能当作本次新权重的评估结果。
