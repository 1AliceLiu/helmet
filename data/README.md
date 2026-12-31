# helmet/data 数据集说明

> 扫描日期：2026-11-18；`helm_finetune_dataset-20261221` 于 2026-12-21 解压并按其随包 `README.md` 补充，2026-12-22 完成清洗与 80/10/10 分组划分（见 4.9）；2026-12-28 完成 `hard-sample` 两批合并（见 4.8）。本文统计的是**当前磁盘实际文件**：符号链接按目标文件读取，YOLO 框从 `labels/**/*.txt` 解析，`soft_hat` 从 labelme JSON 的 `shapes` 统计。
>
> `build_report.json` 是构建时的快照，部分目录后续有清理/改动，可能和当前磁盘不一致；以本文的“当前实际”为准。

## 0. 一句话结论

本目录包含：

- **2 个硬帽基础集**：`helm`（原始 Kaggle 数据）和 `helm-data-aug`（重划分 + 对称颜色增强/平衡训练集）；
- **1 个软帽原始源**：`soft_hat`（图片 + labelme JSON，不是 YOLO 标签）；
- **3 个软帽微调集**：`helm-softhat-v2`（历史）、`helm-softhat-v4`（历史/当前磁盘有清理）、`helm-finetune-v6`（最新，当前推荐）；
- **1 个 C 组混合微调集**：`helm-finetune-v7`（2026-12-22 构建，新数据 train + V6 train 回放/重复采样）；
- **1 个三批合并检测集**：`helm_finetune_dataset-20261221`（2026-12-22 清洗并按来源分组划分为 train/val/test = 954/119/120 张，可用 1193 张图 / 1193 份标签 / 4012 框；3 张缺标图已排除，3 张 JPX 已转 PNG 放入划分）；
- `helm-finetune-v5` 只有构建脚本，没有落盘目录。

当前新训练建议：硬帽基座用 `helm-data-aug`，软帽微调用 `helm-finetune-v6`；`helm-softhat-v2` 和当前 `helm-softhat-v4` 不建议作为新训练集。

## 1. 速查表

除 `soft_hat` 原始 JSON 外，已落盘的训练集都是 **2 类检测**：`0=head`、`1=helmet`。`head` 包含裸头和软帽；`helmet` 是硬质安全帽。

| 目录 | 角色 | train 图 | val 图 | test 图 | train 框 head / helmet | 说明 |
|---|---|---:|---:|---:|---:|---|
| `helm` | 原始 Kaggle helmet/head | 15,887 | 4,641（`valid`） | 2,261 | 89,181 / 43,127 | 原图；`helm.yaml` 只列 train/valid |
| `helm-data-aug` | `helm` 的 7:2:1 重划分 + 对称增强 | 29,379 | 4,558（`valid`） | 2,279 | 89,803 / 89,803 | train 1:1；valid/test 是纯原图 |
| `soft_hat` | 软帽原始爬取 + labelme | 296（全部原图） | — | — | JSON：hat 446 / head 152 / helmet 28 | 不是 YOLO 标签；v4/v6 的软帽源 |
| `helm-softhat-v2` | 旧软帽微调（历史） | 714 | 4,616 | — | 1,866 / 1,445 | 476 旧图 + 238 软帽；val 4,558 + 58 |
| `helm-softhat-v4` | 旧软帽微调（历史） | 662 | 4,683 | — | 795 / 1,458 | 当前磁盘比 build_report 少；val 4,641 + 42 |
| `helm-finetune-v6` | 最新软帽微调 | 1,102 | 4,683 | — | 1,491 / 2,002 | val 是 v4 val 的符号链接 |
| `helm_finetune_dataset-20261221` | 三批合并检测集（已分组划分，2026-12-22；B 组） | 954 | 119 | 120 | 214 / 2,973（train；全划分 268 / 3,744） | 共 1,196 图 / 1,193 标签 / 4,012 框；排除 3 缺标图，3 JPX 转 PNG；原文件未改动；`split_datasets_B.yaml` |
| `helm-finetune-v7` | C 组混合微调集（新数据 train + V6 train 回放/重复采样） | 2,648 | 119 | 120 | 3,353 / 5,029 | 语义框 helmet 60.0% / bare 22.0% / soft hat 18.0%；`split_dataset_C.yaml`；val/test 链接新数据 |
| `helm-finetune-v5` | 仅构建脚本 | — | — | — | — | 无 `data/helm-finetune-v5` 目录 |

> 表中的 `val`/`test` 是 YAML 实际使用的 split；`helm` 的 test 目录存在，但 `helm.yaml` 没有列 test。v2/v4/v6 都没有 test split，只有 train/val；`helm_finetune_dataset-20261221` 和 `helm-finetune-v7` 的 YAML 均列出 train/val/test。
>
> 另有 `hard-sample/`：从平台拉取的、人工标记为误报的 `no_helmet` 图片（2026-12-28 合并后 **297 条**，2026-11-05 ~ 2026-12-26），不是训练 split；详见 4.8。

## 2. 类别、标签格式与目录约定

### 2.1 类别

```text
0 = head    # 裸头 + 软帽（棒球帽、鸭舌帽、遮阳帽、贝雷帽等）
1 = helmet  # 硬质安全帽 / 安全头盔
```

- 模型只有 2 类，**没有单独的 hat 类**。v4/v6 构建时把 `soft_hat` 的 `head` 和 `hat` 都映射到 `0`，`helmet` 映射到 `1`；这是为了让软帽被压回 `head`，避免把软帽判成 `helmet` 漏报违规。
- `soft_hat` 原始 JSON 是 3 种标签：`head`、`hat`、`helmet`；这是标注源，不是模型输出类别。

### 2.2 YOLO 标签

本目录中已落盘的 `labels/**/*.txt` 都是 YOLO 检测格式，每行 5 列：

```text
<class_id> <cx> <cy> <w> <h>
```

其中 `cx/cy/w/h` 都是相对图像宽高的 0~1 归一化值。扫描结果：

- 所有 split 的标签都是 5 列；
- 没有空标签文件、没有坏行；
- 图片与标签按同名 stem 一一对应；
- 上面带 split 的数据集图片全部是 `.jpg`；`helm_finetune_dataset-20261221` 保留源格式，含 `.jpg`、`.jpeg`、`.png`，以及 3 张 `.jpx`（见 4.9）。

### 2.3 符号链接

v2/v4/v6 大量使用符号链接复用旧数据：

- `helm-softhat-v2/train`：476 张旧图和标签指向 `helm-data-aug/{images,labels}/train`；`val` 的 4,558 张指向 `helm-data-aug/{images,labels}/valid`。
- `helm-softhat-v4/val`：4,641 张指向 `helm/{images,labels}/valid`；42 张软帽验证图是本地文件。
- `helm-finetune-v6/val`：整个 `images/val` 和 `labels/val` 指向 `helm-softhat-v4` 的 val。
- `helm_finetune_dataset-20261221/{train,val,test}/{images,labels}`：普通图片/标签为指向本数据集原 `images/`、`labels/` 的文件级相对符号链接；3 张 JPX 转换后的 PNG 是实际文件。统计需按链接目标读取。
- `helm-finetune-v7/images/train`、`labels/train`：为指向新数据 train 和 V6 train 源文件的文件级相对符号链接（重复采样副本名带 `_r2`/`_r3`）；`images/{val,test}`、`labels/{val,test}` 为指向新数据对应目录的目录符号链接。

因此：

- 用 `find labels/val -type f` 可能得到 0，这是正常的；要用 `find -L` 或 `Path.glob` 跟随链接；
- 用 `du`/`rsync` 不带 `-L` 不会复制真实图片；
- 不要单独删除或移动 `helm/valid`、`helm-data-aug/valid`、`helm-softhat-v4/val`，否则 v2/v4/v6 会出现悬空链接。

## 3. 数据集关系

```text
helm（原始 22,789 张，2 类）
 ├─ helm-data-aug（7:2:1 重划分 + 13,427 张 helmet 过采样 + 对称颜色增强）
 │   ├─ helm-softhat-v2（旧图 476 + soft_hat 238；历史）
 │   └─ helm-finetune-v6（helmet 回放 500 来自 helm-data-aug）
 ├─ helm-softhat-v4（helm 回放 + soft_hat + 现场图；历史）
 │   └─ helm-finetune-v6（bare head 200 来自 helm，val 复用 v4）
 └─ soft_hat（296 张原始软帽图 + labelme JSON；v2/v4/v6 的软帽源）
```

v6 同时使用 `helm-data-aug`（helmet 回放）、`helm`（bare head）、`soft_hat`（软帽）和 hard samples；v4 的 helmet 回放来自 `helm`，不使用 `helm-data-aug` train。

注意：`helm-data-aug` 不是 `helm` 的“同 split 增强版”，而是对原始 22,789 张图重新做 **7:2:1 划分**后再增强。两者的 valid/test 不是同一批图，指标不能直接横比。

## 4. 各数据集详解

### 4.1 `helm`：原始硬帽/头部数据集

- 来源：Kaggle `yolo-helmethead`（见仓库根 `README.md` 的链接）。
- 规模：22,789 张，全部原图。
- Split：
  - train：15,887 张，head 89,181 / helmet 43,127（约 2.07 : 1）
  - valid：4,641 张，head 25,868 / helmet 12,404（约 2.09 : 1）
  - test：2,261 张，head 13,217 / helmet 6,751（约 1.96 : 1）
- YAML：`data/helm/helm.yaml` 只声明 train/valid；test 目录存在但未写入 YAML。
- 尺寸：宽 107~7,360、高 112~4,912，宽/高中位约 500/415，包含大量密集小头。
- 用途：原始基线 `yolo26s_helm_20260804_0844`（640）和早期 `yolo26n_helm_20260807_0659`（960）使用。
- 主要问题：类别不平衡 2:1 + 原图颜色单一，旧模型容易学成“亮色=helmet、深色=head”的颜色捷径。

### 4.2 `helm-data-aug`：平衡 + 对称颜色增强训练集

- 来源：`helm` 的 22,789 张原图，重新按 7:2:1 划分：
  - 基础 train 15,952 张（纯原图）
  - valid 4,558 张（纯原图）
  - test 2,279 张（纯原图）
- 训练集增强：新增 **13,427 张 helmet 过采样副本**，总 train 变为 **29,379 张**；然后对全部 train 图做对称颜色/灰度策略：
  - 50% 纯灰度
  - 30% 局部头顶椭圆羽化变色/压暗
  - 10% 全图变色
  - 10% 原图
- 结果：train 框数严格 **head : helmet = 89,803 : 89,803（1:1）**；valid/test 保持原始比例，且 **100% 纯原图、无增强**：
  - valid：head 26,742 / helmet 12,107
  - test：head 11,721 / helmet 5,950
- 文件命名：train 中 `helm_XXXXXX.jpg` 是基础图/其增强版本，`helm_XXXXXX_augN_ID.jpg` 是过采样副本；桶信息不体现在文件名中，valid/test 只有纯原图。
- YAML：`data/helm-data-aug/helm.yaml`，包含 train/valid/test。
- 用途：`yolo26n_helm_20261028_0112`、`yolo26s_helm_20261029_0656`（硬帽主模型）使用。
- 注意：`helm-data-aug` 的 valid/test 与 `helm` 的 valid/test 是不同划分；不要拿两个集合的 mAP 直接比较。

### 4.3 `soft_hat`：软帽原始数据（labelme）

- 规模：296 张 `.jpg` + 296 个同名 `.json`（labelme 格式），另有 `manifest.jsonl`。
- 标注：共 626 个 shape：
  - `hat` 446
  - `head` 152
  - `helmet` 28
- `manifest.jsonl`：421 行爬取元数据（`file`、`kw`、`src`），不是训练标签。
- 图片尺寸：宽 326~3,883，高 390~2,713；中位约 924×1,200，整体比 `helm` 的监控小头大很多。
- 去重/切分：`sense*` 连拍每组只保留前 2 张，去重后 209 张；v4 按来源分组 8:2 切分为 **167 张 train 底图 / 42 张 val**。v6 复用同一套 167/42。
- 当前目录没有 `labels/` 或 `_review/`；`utils/label_soft_hat.py` 可以生成 3 类 YOLO 标签/复核图，但 v4/v6 构建脚本直接读 JSON。
- 用途：v2/v4/v6 的软帽来源；v4/v6 将其中的 `hat`/`head` 映射为 class 0，`helmet` 映射为 class 1。
- 注意：原始 JSON 中有 28 个 `helmet` 框，构建时会保留为 class 1（背景中的真实安全帽）；如果只想让软帽图只含软帽，需要单独复核这些框。

### 4.4 `helm-softhat-v2`：第一版软帽微调集（历史）

- 规模：train 714 张 / val 4,616 张。
- 组成：
  - train：476 张旧图（符号链接到 `helm-data-aug/train`）+ 238 张软帽图（本地文件）
  - val：4,558 张旧图（符号链接到 `helm-data-aug/valid`）+ 58 张软帽图
- 框数：
  - train：head 1,866 / helmet 1,445
  - val：head 26,833 / helmet 12,112
- 软帽原始标签统计（构建报告）：`hat` 377、`helmet` 23、`head` 130；最终标签按 2 类映射。
- 构建脚本：当前仓库没有保留 v2 的构建脚本（历史产物）。
- 用途：早期软帽微调（v2/v3 阶段），不是当前推荐训练集。
- 注意：val 用的是 `helm-data-aug/valid`，不是 v4/v6 的 `helm/valid`；和 v4/v6 指标不可直接横比。

### 4.5 `helm-softhat-v4`：软帽微调集（历史；当前磁盘有清理）

- YAML：`data/helm-softhat-v4/helm.yaml`，train/val。
- 构建脚本：`utils/build_soft_hat_finetune_v4.py`；`build_report.json` 是 2026-11-04 的快照。
- 当前实际磁盘统计（2026-11-18）：
  - train：**662 张**，head 795 / helmet 1,458
  - val：**4,683 张**（4,641 张 `helm/valid` 符号链接 + 42 张软帽本地图），head 25,943 / helmet 12,409
- 当前 train 组成（按文件名前缀）：
  - `softv4_*`：287 张（软帽变体）
  - `helmv4_helm_*`：290 张（helm 回放）
  - `helmv4_site_*`：50 张（现场图增强）
  - `site_*`：35 张（现场原图）
  - 现场图历史来源：`temp/cam2669_live/traindata`（cam1385/1912/1942/2666/2667/2668/2669/2676；当前 `temp/` 已清空）
- 与历史报告不一致：
  - `build_report.json` 记录 `train_images=728`、head 1,004 / helmet 1,507；
  - 实验总结记录“728 构建 + 41 直拷 = 769 张，head 1,004 / helmet 1,682”；
  - 当前磁盘只有 662 张，说明 2026-11-06 之后有清理/改动。**当前目录不能精确复现 2026-11-04/05 的 v4 训练 run**；需要历史快照。
- 用途：`yolo26s_helm_soft_hat_20261104_1506`、`20261104_1644`、`20261105_0925`。
- 注意：v6 的 val 直接链接到本目录的 `images/val`、`labels/val`，不要删除本目录的 val。

### 4.6 `helm-finetune-v6`：最新软帽微调集（当前推荐）

- YAML：`data/helm-finetune-v6/helm.yaml`，train/val；val 是 `helm-softhat-v4` val 的符号链接。
- 构建脚本：`utils/build_522_finetune_v6.py`；`build_report.json` 与当前磁盘一致。
- 当前实际：
  - train：**1,102 张**，head 1,491 / helmet 2,002
  - val：**4,683 张**（与 v4 相同，head 25,943 / helmet 12,409）
- 训练集来源：
  - `helmet_*`：500 张（`helm-data-aug` 回放，纯安全帽/混合场景）
  - `bare_*`：200 张（`helm` 裸头）
  - `hat_*`：341 张（`soft_hat` 软帽，167 张底图 × 2 + 7 个额外副本）
  - hard samples：61 张（文件名是现场时间戳，`manifest.csv` 中 `source=hard`，来自 `yolo-hard-samples-20261106_154949.zip`；该 zip 当前不在仓库中，61 张已落盘在 train）
- 桶分布：original 313、gray 312、full 208、local 208、real 61。
- `manifest.csv`：1,102 行，记录 `image/source/scene/bucket/head/helmet/.../review_status`；`review_status` 中 500 条 `accepted_high_confidence`、61 条 `user_provided_hard_sample`，其余为空。
- `ambiguous/`：26 个待复核候选（`review.csv` + `images/` 符号链接）和 2 张 contact sheet（`contact_001.jpg`、`contact_002.jpg`）。
- 目标比例：名义 `helmet : bare_head : hat = 5:2:2`；实际语义框为 helmet 2,002 / bare 751 / hat 740，模型 class 框为 head 1,491 / helmet 2,002（约 1:1.34）。hard samples 是后加的，实际比例不再严格等于 5:2:2。
- 用途：`yolo26s_helm_soft_hat_20261107_1606`（最新软帽模型）。
- 注意：val 不是独立副本，而是链接到 v4；v4 val 一变，v6 的验证集就变。

### 4.7 `helm-finetune-v5`：只有构建脚本

- `utils/build_balanced_finetune_v5.py` 存在，输出目录应为 `data/helm-finetune-v5`，但当前磁盘没有该目录。
- v5 的目标是 bare head : soft_hat : helmet = 930 : 930 : 930 框；v6 在其基础上重构，当前以 v6 为准。

### 4.8 `hard-sample`：平台标记的 no_helmet 误报

- 来源：VideoInspector 平台告警页（`https://iot.mediumvis.com:8090/protal/ai-alarm/view`）中人工标记为**误报**的 `no_helmet` 告警。脚本通过同一平台 API 拉取：`alarmType=no_helmet&falseAlarm=1`。
- **2026-12-28 合并记录**：将新采集目录 `data/hard-sample-20261119/`（2026-11-19 ~ 2026-12-26，134 条）合并进 `data/hard-sample/`，合并后共 **297 条**；原 163 条文件和 `20261119` 的 134 条均保留，源目录已移除，合并前旧 `manifest.csv`/`alarms.json` 备份在 `/tmp/opencode/hard-sample-premerge-20261228/`。
- 数量：**297 条**，297 个唯一 `id`/`framePath`；36 路摄像头；时间范围 **2026-11-05 17:25:24 ~ 2026-12-26 16:02:01**（原 163 条 + 新增 134 条）；全部为 1920×1080。
- 目录结构：
  - `raw/`：297 张平台原始证据图，保留红框和红色 `no_helmet` 标签；
  - `images/`：297 张去掉红色 OSD 的整帧图，不画绿框；
  - `manifest.csv`：297 行，按 `eventTime,id` 排序，含 `id/cameraId/eventTime/topConfidence/framePath/falseAlarmTime/falseAlarmRemark/bboxes/detectionsJson/raw_file/clean_file/clean_status`；
  - `alarms.json`：平台 API 原始记录（297 条）；
  - `failures.json`：下载失败列表（当前为空）。
- 统计：281 条单人框，16 条双人框；`topConfidence`（no_helmet 置信度）0.502~0.877，中位 0.670；297 条 `clean_status=ok`。
- 清理方式：只对 person bbox 边缘窄带（2026-12-28 新增 134 条使用约 4px 窄带 + 标签区域）内的红色像素做 mask，3×3 膨胀后 Telea inpaint；新增批平均修复像素约占全图 1.15%、最大 3.2%，不强改整块背景。旧 163 条保留原有清理结果。
- 用途：**未用于训练**；用于误报分析/困难负样本筛选。原有 163 条被 A/B/C 最终评估固定清单 `experiments/final_eval_20261223/test_lists/field_false_alarm.csv` 引用，本次新增的 134 条**不在该固定评估集中**；`images/` 没有 YOLO 标签，不能直接当训练集。
- 注意：
  - 这些是**平台人工标记的误报**，不是逐张重新核验的 GT；
  - `images/` 的 OSD 擦除是启发式（只擦红色框/标签附近红像素），训练前仍需人工确认；
  - 没有 YOLO 标签；`bboxes` 只是平台 person 框，不能直接当训练标签；
  - 外部 portal 可能需要登录/网络访问；默认脚本使用内部 API，可用 `--base-url` 覆盖。
- 复现：`.venv/bin/python utils/fetch_false_no_helmet.py`；
  新批（2026-11-19 起）：`.venv/bin/python utils/fetch_false_no_helmet.py --start-time '2026-11-19 00:00:00' --out data/hard-sample-20261119`。如果走外部 portal：
  `.venv/bin/python utils/fetch_false_no_helmet.py --base-url https://iot.mediumvis.com:8090/protal/ai-alarm --insecure`（可能需要登录/网络可达）。

### 4.9 `helm_finetune_dataset-20261221`：三批合并检测集（2026-12-22 已清洗与分组划分）

- 来源：`data/total_final_dataset-20261221.zip` 解压；由三个批次复制合并，源图片、源标签和原目录保持不变，无同名冲突，没有生成图片、空标签或重新标注。
- 批次明细（随包 `README.md`）：

| 原批次 | 图片数 | 标签 TXT 数 | 框数 |
|---|---:|---:|---:|
| `Internet_data/images` + `Internet_data/labels` | 339 | 336 | 693 |
| `Internet_data/batch_20261215_dark` | 70 | 70 | 275 |
| `Internet_data/batch_20261207_800` | 787 | 787 | 3,044 |
| 合计 | 1,196 | 1,193 | 4,012 |

- 标签：2 类 YOLO 检测，`0=head`、`1=helmet`；共 head 268 框、helmet 3,744 框；全部为 5 列有效标签。
- 原始目录内容（保持不改动）：
  - `images/`：1,196 张原图，保留原文件名和格式（实测 `.jpg` 416、`.jpeg` 12、`.png` 765、`.jpx` 3）；
  - `labels/`：1,193 份同名 YOLO TXT；
  - `classes.txt`：类别顺序（`head`、`helmet`），位于数据集根目录，不混入 `labels/`；
  - `labeled_images.txt`：1,193 张有标签图片的相对路径（每行 `./images/文件名`），为合并时原始清单；
  - `merge_manifest.csv`：1,196 行逐图源路径、目标路径、图片/标签 SHA-256 和框数；
  - `merge_summary.json`、`audit_report.json`：数量/批次统计、缺标与 JPX 清单、只读审计结果。
- 原始完整性核验：复制图片和 TXT 均与来源核对 SHA-256；标签检查了类别编号、5 列、有限数值、归一化范围和框边界。`dataset_audit.py --classes 2` 审计 1,193 张受支持格式图片，无解码失败、无效框或重复框；工具统计 4,009 框，加上未扫描的 3 张 JPX 对应的 3 框，合计 4,012 框。3 个 `unmatched_txt` 对应 3 张 JPX 图片，不是标签丢失。

#### 2026-12-22 数据清洗、分组与划分记录

- **处理日期**：2026-12-22（Asia/Hong_Kong）
- **处理脚本**：`utils/split_total_final_dataset.py`（固定随机种子 `20261222`；`--self-check` 可复核现有划分）
- **用途与已执行训练**：用于 `20261222_微调实验方案.md` 的 B、C 组微调，初始权重 `runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt`。新数据 `train` 供 B 组训练，并与 V6 train 组成 C 组 `helm-finetune-v7`；同一新数据 `val` 供 B/C 训练期早停/选择 `best.pt`；新数据 `test` 独立保留用于最终评估，不参与训练、调参或早停。
  - **B 组（2026-12-22）**：run ID `yolo26s_helm_finetune_B_20261222_1027`，数据 `split_datasets_B.yaml`（train 954 / val 119）；实际训练 25 epochs 早停（best epoch 10，val mAP50-95 0.59057，best.pt 已保存），记录见 `experiments/20261222-085142-finetune-plan-run-002/` 和 `logs/2026-12-22/20261222-085142-finetune-plan-train-B-001.log`；未用 test 训练、调参或早停。
  - **A 组基线评估（2026-12-22）**：固定独立测试口径见 `experiments/20261222-085142-finetune-plan-run-001/protocol.md`（含新数据 test 120、V6 val 4,683、子集和 hard-sample 163 帧）；A 结果 `eval_A.json`/`summary.json`。
  - **C 组（2026-12-22）**：run ID `yolo26s_helm_finetune_C_20261222_1112`，数据 `helm-finetune-v7/split_dataset_C.yaml`（train 2,648 / val 119 与 B 共享新数据 val）；实际训练 33 epochs 早停（best epoch 18，val mAP50-95 0.58098，best.pt 已保存），记录见 `experiments/20261222-085142-finetune-plan-run-003/` 和 `logs/2026-12-22/20261222-085142-finetune-plan-train-C-001.log`；未用 test 训练/调参/早停。
  - **最终统一评估（第 7 步，2026-12-22）**：A/B/C 使用同一固定独立测试口径评估完成，B/C 结果 `experiments/20261222-085142-finetune-plan-run-002/eval_B.json`、`...-run-003/eval_C.json`，最终报告 `reports/finetune_20261222_final_report.md`（现场漏报警率因缺固定完整真值事件集为 `null`）。
- **缺标图片处理**：3 张缺标图片从划分中排除，不生成空 TXT、不当作负样本，原图仍保留在 `images/`；清单见 `excluded_missing_labels.txt`：
  - `images/pexels_10383595.jpg`
  - `images/pexels_17064905.jpg`
  - `images/pexels_4754261.jpg`
- **JPX 处理**：3 张 `.jpx` 保持原文件不变，在划分目录中转为 RGB PNG（用 Pillow 解码，尺寸不变），标签跟随到同一 split，原文件名与转换后文件名 stem 一致；映射见 `split_summary.json`：
  - `images/sellen10_p14_134.jpx` → `val/images/sellen10_p14_134.png`（标签 `val/labels/sellen10_p14_134.txt`）
  - `images/sellen10_p25_207.jpx` → `val/images/sellen10_p25_207.png`（标签 `val/labels/sellen10_p25_207.txt`）
  - `images/sellen10_p28_228.jpx` → `val/images/sellen10_p28_228.png`（标签 `val/labels/sellen10_p28_228.txt`）
- **第一批（原 339 图批次）粗框/候选框检查**：336 张有标签图片共 693 框，全部为 `helmet` 类（head 0 框）；框面积中位数 0.00129，383/693（55.3%）框面积小于 0.2%，2 框大于 30%（最大 0.351），单图最多 39 框。判定第一批确实存在小候选框/主目标粗框和缺少 head 标注的情况；本次**未重标、未增删框**，原标签保留并在此记录，训练/评估时需注意该批标签质量。
- **分组规则**：按来源/工地/活动/拍摄系列分组，共 998 个可用 group；group 不跨 split：
  - Pexels：按 EXIF 摄影师/版权字段，以及照片 ID 相邻（间隔 ≤30）的连续拍摄簇合并；
  - `hard_hat_workers*`：逐张独立 group（公开汇编数据集，检查未发现连续系列/近重复）；
  - 其余 web/color/green/clark/klein/sellen/rescue 等：按文件名中的来源品牌、系列或同一 PDF/图集合并（如 `clark`、`color_habitat`、`klein`、`studson`、`web_shwd`、`sellen10`、`sellen12` 等）。
- **划分结果**（可用 1,193 张，排除 3 张；实际 954 / 119 / 120，比例 80.0% / 10.0% / 10.1%）：

| 划分 | 图片/标签 | 总框 | head 框 | helmet 框 | 含 head 图片 | 原批次 base / dark / 800 图片 |
|---|---:|---:|---:|---:|---:|---|
| train | 954 | 3,187 | 214 | 2,973 | 85 | 269 / 56 / 629 |
| val | 119 | 420 | 27 | 393 | 11 | 34 / 7 / 78 |
| test | 120 | 405 | 27 | 378 | 10 | 33 / 7 / 80 |

- **子集分散**：文件名含 `night` 的暗光代理子集 train/val/test = 13/1/1；文件名以 color/green/yellow/orange/red/purple/pink/brown/blue 开头的彩色代理子集 = 32/4/4，未集中到单一划分。
- **产出文件**（均在 `data/helm_finetune_dataset-20261221/` 下）：
  - `train/`、`val/`、`test/`：`images/` 和 `labels/` 子目录；普通图片与标签为指向原 `images/`、`labels/` 的相对符号链接（不复制、不修改原文件），JPX 转换后的 PNG 为实际文件；
  - `split_datasets_B.yaml`：**B 组实验 YAML**，`path` 指向本目录，`train: train/images`、`val: val/images`、`test: test/images`，`nc: 2`；
  - `total_final_dataset-20261221.yaml`：同划分的独立 YAML（`path` 已更新为本目录），字段与 B 组一致；
  - `split_manifest.csv`：1,196 行逐图划分清单，记录原路径、划分、group、来源批次、框数和 JPX/缺标说明；
  - `split_summary.json`：种子、统计、分组原则、排除/转换清单和第一批标签审计；
  - `excluded_missing_labels.txt`：3 张缺标图片清单。
- 验证：原始图片/标签 SHA-256 与 `merge_manifest.csv` 一致（0 处改动）；划分内 1,193 张图片全部可解码、标签全部有效且与框数一致；同一 group 未跨划分；`utils/split_total_final_dataset.py --self-check` 通过。
- 遗留注意：
  - 第一批候选框/粗框与漏标风险仍在，未做人工重标；
  - 原 800 批次历史清单缺失的 13 张图片不在此次合并中；
  - V6 val 独立保留，不并入本数据集的 train/val/test；
  - 训练/评估使用：B 组 run `yolo26s_helm_finetune_B_20261222_1027` 使用本数据集 train/val；A/B/C 最终统一评估均按固定口径在本数据集 test 上评估（`reports/finetune_20261222_final_report.md`），test 未用于训练/调参/早停。

### 4.10 `helm-finetune-v7`：C 组混合微调集（2026-12-22 构建）

- **用途与已执行训练**：`20261222_微调实验方案.md` 的 C 组训练数据，初始权重 `runs/detect/yolo26s_helm_soft_hat_20261107_1606/weights/best.pt`。2026-12-22 已执行 C 组微调 run `yolo26s_helm_finetune_C_20261222_1112`（配置 epochs=36，实际 33 epochs 早停，best epoch 18，实际优化步数 1390，best.pt 保存）；记录见 `experiments/20261222-085142-finetune-plan-run-003/` 和 `logs/2026-12-22/20261222-085142-finetune-plan-train-C-001.log`。C 组已按固定口径完成第 7 步独立测试评估（`...-run-003/eval_C.json`、`reports/finetune_20261222_final_report.md`），test 未用于训练/调参/早停。
- **构建日期/脚本**：2026-12-22（Asia/Hong_Kong），`utils/build_finetune_v7.py`（seed `20261222`，支持 `--self-check`）；保留原 `helm_finetune_dataset-20261221` 与 `helm-finetune-v6` 不改动。
- **来源与构成**：
  - 新数据 `helm_finetune_dataset-20261221` 的 train 全部 954 张（3,187 框：head 214 / helmet 2,973）完整保留，不删除新图片；新数据没有软帽语义子标签，214 个 head 框经抽样目视检查未发现明显软帽，语义上计入 `bare_head` 并记录在 manifest；
  - 旧数据 `helm-finetune-v6` 的 train 全部 1,102 张（helmet 500 / bare 200 / hat 341 / hard 61 张）完整回放；利用 V6 manifest 与 `soft_hat` 原始 labelme JSON 还原语义框：helmet 2,002、bare_head 751、soft_hat 740；
  - 为达到语义框目标比例，对 V6 旧样本做适当重复采样（不重标、不增强）：
    - 全部 V6 bare（200 张）与 hat（341 张）各重复 1 次（`replay_index=2`，新增 541 张图；新增 bare 740 框、hat 740 框、helmet 54 框）；
    - 另选 22 张 bare 图（合计 139 个 bare 框）和 29 张不同场景的 hat 图（每张 1 个 hat 框，共 29 框）再重复 1 次（`replay_index=3`，新增 51 张图）。
- **结果核算**（按实际标签和语义映射统计）：
  - train：**2,648 张**（新数据 954 + V6 原始 1,102 + 重复采样 592），标签 2,648 份；模型类别框 head 3,353 / helmet 5,029，共 8,382 框；
  - 语义框：helmet 5,029（**60.0%**）、bare_head 1,844（**22.0%**）、soft_hat 1,509（**18.0%**），落在方案目标范围内（helmet 55%～65%、bare 20%～25%、soft hat 15%～20%）；
  - 文件名：新数据与 V6 train 无同名冲突；重复样本输出名加 `_r2`/`_r3` 后缀，全部 2,648 个文件名唯一，未静默覆盖；
  - 图片/标签均为指向来源数据集文件的相对符号链接。
- **验证数据**：`images/val`、`labels/val` 为指向 `data/helm_finetune_dataset-20261221/{images,labels}/val` 的目录符号链接（与 B 组同一 119 张新数据 val）；`images/test`、`labels/test` 同理指向新数据 test（120 张独立测试）。V6 val 保持在 `data/helm-finetune-v6/val` 独立不混入。
- **产出文件**（均在 `data/helm-finetune-v7/` 下）：
  - `split_dataset_C.yaml`：**C 组实验 YAML**，`path` 指向本目录，`train: images/train`、`val: images/val`、`test: images/test`，`nc: 2`；
  - `manifest.csv`：2,648 行逐图清单，记录来源数据集/类别/scene、replay_index、语义框数（helmet/bare/hat）和模型类别框数；
  - `build_summary.json`：目标/实际语义比例、构成与重复规则、验证口径。
- 验证：`utils/build_finetune_v7.py --self-check` 通过；2,648 行标签解析与 manifest 框数/语义框数一致；新数据 train 954 张全在，V6 train 1,102 张全在，V6 val 无一行混入；val/test 分别 119/120 张。

### 4.11 其他文件

- `build_report.json`：各数据集构建时的统计快照；v4 已与当前磁盘不一致，v6 与当前一致。
- `helm-finetune-v6/manifest.csv`：v6 的逐图来源/桶/框数/复核状态清单，不是 YOLO 训练标签。
- `soft_hat/manifest.jsonl`：`soft_hat` 的爬取元数据，不是标注。
- `labels/*.cache`：Ultralytics 生成的标签缓存，可删除后重建；不要把它当标注源。
- `helm-finetune-v6/ambiguous/contact_*.jpg`：人工复核用拼图，不是训练图。

## 5. 训练 run 与数据集的对应关系

| run | data | imgsz | 说明 |
|---|---|---:|---|
| `yolo26s_helm_20260804_0844` | `helm` | 640 | 原始基线 |
| `yolo26n_helm_20260807_0659` | `helm` | 960 | 早期 n 模型 |
| `yolo26n_helm_20261028_0112` | `helm-data-aug` | 960 | 阶段一：1:1 + 增强 |
| `yolo26s_helm_20261029_0656` | `helm-data-aug` | 960 | 硬帽主模型（对称去色） |
| `yolo26s_helm_soft_hat_20261104_1506` | `helm-softhat-v4` | 960 | 软帽微调（早期） |
| `yolo26s_helm_soft_hat_20261104_1644` | `helm-softhat-v4` | 960 | 软帽微调（早期） |
| `yolo26s_helm_soft_hat_20261105_0925` | `helm-softhat-v4` | 960 | 软帽微调（并入现场图） |
| `yolo26s_helm_soft_hat_20261107_1606` | `helm-finetune-v6` | 960 | 最新软帽微调 |

详细实验结论见 `runs/detect/安全帽检测模型改进思路与实验总结.md`。

## 6. 选择建议

- **新硬帽基座/从头训练**：用 `helm-data-aug`。它的 train 已做 1:1 平衡和对称颜色增强，valid/test 是纯原图。
- **新软帽微调**：用 `helm-finetune-v6`。它是最新构建、来源和桶分布最完整的软帽集。
- **只做旧 run 复现**：`helm-softhat-v4` 需要历史快照；当前磁盘 662 张不等于训练时的 728/769 张。
- **不要用于新训练**：`helm-softhat-v2`（历史中间集）。
- **软帽源数据**：`soft_hat` 的 JSON 是标注源；不要直接把它当 YOLO 数据集训练，先用构建脚本映射类别和切分。
- **不要混用验证集**：v2 的 val 是 `helm-data-aug/valid` + 58 软帽；v4/v6 的 val 是 `helm/valid` + 42 软帽。两套 val 的图不同，mAP 不能直接横比。
- **hard-sample 不是现成训练集**：它是平台标记的误报原图/去 OSD 图，没有 YOLO 标签；用于误报分析和困难样本筛选，训练前需要人工标注。
- **新数据（20261221）已划分可用，但仍有标签质量注意**：已按来源分组划分 954/119/120，B 组使用 `helm_finetune_dataset-20261221/split_datasets_B.yaml`；3 张缺标图已排除，3 张 JPX 已转 PNG。第一批仍含候选框/粗框且无 head 标注，训练/正式评估前应留意或补标；新数据 test 独立保留，V6 val 不混入。
- **C 组混合微调**：使用 `helm-finetune-v7/split_dataset_C.yaml`（新数据 train 954 + V6 train 1,102 + 重复采样 592，语义框 60/22/18）；val/test 链接新数据划分；V6 val 独立用于原场景回归评估。

## 7. 已知差异与注意事项

1. `helm` 与 `helm-data-aug` 是不同 split：前者 15,887/4,641/2,261，后者 15,952/4,558/2,279（基础原图），不能把 valid/test 当成同一批数据。
2. `helm-data-aug` 的 train 框是 1:1，但 valid/test 仍是约 2:1；训练平衡不等于验证分布平衡。
3. `helm-softhat-v4` 当前磁盘 662 张，`build_report.json` 写 728 张，实验总结写 769 张；当前目录已被清理，复现旧 run 需要历史快照。
4. `helm-finetune-v6` 的 val 是 v4 val 的符号链接；v6 自己没有独立 val 副本。
5. `soft_hat` 原始 JSON 是 3 类（head/hat/helmet），模型是 2 类；`hat` 映射到 `head` 是刻意行为。
6. v6 的 hard samples 是 5:2:2 构建后追加的，实际 class 框比约 1:1.34（head:helmet），不是名义 5:2:2。
7. `helm` 的 YAML 没有 test；`helm-data-aug` 的 YAML 有 test；v2/v4/v6 只有 train/val；`helm_finetune_dataset-20261221` 和 `helm-finetune-v7` 的 YAML 均列出 train/val/test。
8. 统计时要用 `find -L` / `Path.glob` 跟随符号链接；直接用 `find -type f` 会低估 v2/v4/v6 的 val 数量，也会漏掉 v7 的符号链接训练图。
9. `labels/*.cache` 是 Ultralytics 缓存，不是数据；删除后会自动重建。
10. `soft_hat/manifest.jsonl` 是爬取来源清单，不是标注文件；标注在 296 个同名 JSON 里。
11. `hard-sample/` 是平台人工标记的 `no_helmet` 误报，不是逐张复核的 GT；`images/` 的 OSD 擦除是启发式，且没有 YOLO 标签，不能直接当训练集。
12. `helm_finetune_dataset-20261221` 已于 2026-12-22 清洗并分组划分为 954/119/120（可用 1,193 图 / 1,193 标签 / 4,012 框）；3 张缺标图片已排除且没有空 TXT，也不是已确认负样本；3 张 `.jpx` 在划分目录中转为 PNG（原 `.jpx` 保留），因此划分数比原始合并数少 3 张是预期结果。
13. `helm-finetune-v7` 的语义比例基于 V6 manifest + `soft_hat` JSON 还原，并将 V6 hard 的 11 个 head 框及新数据的 214 个 head 框计入 `bare_head`；新数据无独立软帽语义标签，若后续人工复核发现其中含软帽，应以复核结果修正语义计数并重新检查比例。

## 8. 统计口径

- 扫描时间：2026-11-18；`helm_finetune_dataset-20261221` 原始数字来自 2026-12-21 解压后的随包 `README.md`、`merge_summary.json`、`merge_manifest.csv` 与 `audit_report.json`（并核对磁盘文件数）；2026-12-22 划分统计来自 `split_manifest.csv`、`split_summary.json` 及磁盘实际文件/符号链接核对；`helm-finetune-v7` 统计来自 `manifest.csv`、`build_summary.json` 及实际标签解析。
- 图片：按扩展名 `.jpg/.jpeg/.png/.bmp/.webp` 统计；带 split 的数据集实际全部为 `.jpg`，合并集保留源格式并含 3 张 `.jpx`。
- 标签：读取 `labels/<split>/*.txt`，按第一列类别计数；所有标签为 5 列 YOLO 格式。
- 符号链接：按目标文件读取并统计；`helm-finetune-v6/images/val`、`labels/val` 等目录链接已跟随。
- `soft_hat`：按同名 labelme JSON 的 `shapes[].label` 统计，不读取不存在的 YOLO `labels/`。
- `hard-sample`：按平台 `alarmType=no_helmet&falseAlarm=1` 拉取；2026-12-28 合并后 297 条（163 原有 + 134 新采集），`raw/` 和 `images/` 各 297 张；统计来自 `manifest.csv`。
- 尺寸：用 OpenCV 读取图片宽高；表中只给范围/中位数，不是训练时的 letterbox 尺寸。
