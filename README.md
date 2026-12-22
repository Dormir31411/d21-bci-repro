# D21 BCI Competition IV 2a 复现基线

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25278845.svg)](https://doi.org/10.5281/zenodo.25278845)

本目录是 D21 项目的权威复现版本。内容包括 v1 基线（三个运动想象基线的跨 session 与留一被试 LOSO 评估、误差分析、训练量匹配的 W5 敏感性分析）、v2 与 v2b 黎曼重居中扩展、六类别对二分类复核、换人/换记录匹配诊断，以及跨数据集核验（含 Wang2025 上的留一被试重居中）；另附一项预训练基础模型的只读可行性核验（结论为不做）。

- 完整中文工作稿：`report_zh.md`
- 英文报告：`report_en.md`
- 数字与脚本对应关系：`HANDOFF.md`
- 脚本：`scripts/`（25 个：v1 15 个（w1–w5）、v2 与 v2b 各 1 个、六类别对 1 个、换人/换记录匹配 1 个、跨数据集 6 个，见下文）
- 当前结果：17 个 CSV 与 7 份 Markdown 汇总（v1 的 7 个 CSV；v2、v2b 各 1 个 CSV；六类别对 1 个；换人/换记录匹配 2 个；跨数据集 5 个；汇总含 v2、v2b、W5、六类别对、换人/换记录匹配各 1 份与跨数据集 2 份）
- 图：`figs/`（6 张）

## 目录约定

脚本、结果和报告纳入版本控制，原始数据不纳入版本控制。脚本按以下相对布局定位数据：

```text
D21_BCI/
├── data/                         # MOABB 原始数据，位于仓库外
└── release/
    └── d21-bci-repro/            # 本目录，所有命令从这里执行
        ├── scripts/
        ├── results/
        └── figs/
```

因此，从本目录看，数据目录为 `../../data`。移动本目录时应保持这一相对关系。不要移动或修改原始 `.mat` 文件。

## 环境

已核验的环境为 Python 3.12.14，依赖版本见 `requirements.txt`。Windows 下已有 conda 环境可直接使用：

```bat
conda activate bci
```

也可在新环境中安装：

```bat
python -m pip install -r requirements.txt
```

首次下载数据需要联网。MOABB 使用上游下载源；原始数据不会随本仓库分发。

跨数据集脚本（`scripts/xds_*.py`）不在 `bci` 环境里跑：`requirements.txt` 钉的 `moabb==1.7.2` 没有 `Wang2025` 加载器，需要另建独立 venv（`python -m venv`，不加 `--system-site-packages`），在其中本地安装 commit `555d14a` 的 moabb 源码包（装成 `moabb 1.8.0`）与 `mne 1.13.2`；不要在 `bci` 环境里升级 moabb。数据与镜像目录都落在仓库外的固定目录（独立 venv、原始数据与镜像根的位置见 `XDS_LOSO_PROTOCOL.md` 的「运行约束」），不随本仓库分发；本机当前网络状态下需要 SakuraCat 的增强模式（TUN）才能访问数据源。版本与运行参数见 `CROSS_DATASET_PROTOCOL.md` 的「运行约束」。

## 快速检查

以下命令只读取被试 1 的数据并打印结构，不覆盖 `results/` 或 `figs/`：

```bat
python scripts/w1_3_structure.py
```

预期关键输出：`X (576, 22, 1001)`，四类各 144 条，每 session 288 条。

## 完整复现顺序

**警告：以下命令会重新计算并覆盖同名结果或图。请在新克隆或副本中运行，不要直接在需要保留的 v1 目录中执行。**

```bat
python scripts/w1_2_download.py
python scripts/w1_3_structure.py
python scripts/w1_4_plots.py

python scripts/w2_1_csp_lda.py
python scripts/w2_2_all_subjects.py --subjects 1-9
python scripts/w2_3_diagnose.py
python scripts/w2_4_summary_plot.py

python scripts/w3_0_peek.py
python scripts/w3_1_mdm.py
python scripts/w3_2_tangent.py
python scripts/w3_3_all_subjects.py
python scripts/w3_4_confusion.py

python scripts/w4_1_loso.py
python scripts/w4_2_error_analysis.py
python scripts/w4_3_class_pairs.py

python scripts/w5_matched_gap.py
```

扩展实验（单独运行，输出到独立文件，不覆盖 v1）：

```bat
python scripts/v2_riemannian_recenter.py
python scripts/v2b_calibration_recenter.py
```

`scripts/w1_2_download.py` 仅显式下载被试 1；后续脚本会按需要下载其余被试。`scripts/w2_2_all_subjects.py` 还会额外生成 `results/w2_csp_all_subjects.json`，该文件不属于 v1 的 7 个基线 CSV。

## 结果核对

主要数字与允许浮动见 `HANDOFF.md` 第 4、5 节。当前基线的关键结果为：

| 方法 | 跨 session 四分类 | 原 gap | W5 匹配后 gap |
|---|---:|---:|---:|
| CSP+LDA | 0.5949 ± 0.1665 | 0.0968 | 0.1014 |
| MDM | 0.5737 ± 0.1337 | 0.0530 | 0.0598 |
| 切空间+LR | 0.6701 ± 0.1132 | 0.0737 | 0.0863 |

原 gap 与 W5 gap 是不同训练量下的描述性协议差，必须并列报告。W5 使用 9 名被试、每名 10 次分层子采样；重复用于估计抽样波动，不能把重复次数当作独立被试数。

## 溯源说明

- 本仓库是发布快照：只包含脚本、结果、图、协议、报告与数字底稿；开发期的过程文件（对话记录、审稿清单、逐周记录、交接地图等）不随本快照发布。
- 文档中出现的 commit 短哈希（如 `6ce29d9`、`eeba57b`、`e5080ff`）、开发分支名 `v2-recentering` 与标签 `v1.0` / `v1.1` 指向公开前的本地历史，在本仓库中不可解析；协议与结果的对应关系以 `results/*.csv` 与各 `*_PROTOCOL.md` 的内容为准。
- 各协议文件在结果产生之前固定，结果产生后未再修改。
- 本快照的代码以 MIT 许可发布（见 `LICENSE`）；数据来源、许可与署名见 `NOTICE`；引用格式见 `CITATION.cff`。

## 基线范围

v1 固定当前分析方法、划分、超参数和结果。后续协方差对齐或其他扩展应作为 v2 单独记录，不覆盖本基线。原始数据、下载缓存、Python 缓存和压缩包不纳入版本控制。

## V2 扩展：按被试黎曼均值重居中

预设方案见 `V2_PROTOCOL.md`，独立运行命令为：

```bat
python scripts/v2_riemannian_recenter.py
```

输出 `results/v2_recenter_subject.csv` 与 `results/v2_recenter_summary.md`，不覆盖 v1 结果。脚本先逐被试核对原 LOSO 切空间基线，不一致则停止。该实验使用目标 session 的无标签协方差进行预测前重居中，属于适应性/直推式评估，部署场景与原基线不同。

## V2b 扩展：仅用目标被试校准段重居中

预设方案见 `V2B_PROTOCOL.md`，独立运行命令为：

```bat
python scripts/v2b_calibration_recenter.py
```

输出 `results/v2b_calibration_subject.csv` 与 `results/v2b_calibration_summary.md`。留出被试的参考均值只由自身 `0train` 的 288 条无标签协方差估计，`1test` 不参与；这对应“目标被试有无标签校准段”的适应性评估，仍不代表零校准部署。

## 六类别对二分类复核

预设方案见 `W4_3_PROTOCOL.md`，独立运行命令为：

```bat
python scripts/w4_3_class_pairs.py
```

输出 `results/w4_class_pairs_subject.csv` 与 `results/w4_class_pairs_summary.md`。脚本先核对 feet–tongue 逐被试准确率与 `results/w4_feet_tongue.csv` 的 `ft_within` 逐项相等（容差 1e-12），不通过即退出且不写任何结果文件。

## 换人/换记录匹配诊断（W4_4）

预设方案见 `W4_4_PROTOCOL.md`，独立运行命令为：

```bat
python scripts/w4_4_matched_loso.py
```

输出 `results/w4_matched_loso_pair.csv`、`results/w4_matched_loso_subject.csv` 与 `results/w4_matched_loso_summary.md`；加 `--summary-only` 只从已有 CSV 重算汇总并与逐被试 CSV 交叉核对（容差 1e-12）。主检验只对 CSP+LDA 做（9 个逐被试差的双侧符号翻转置换，穷举 512 种符号组合），切空间与次要条件只作描述性，不追加显著性结论。

## 跨数据集核验（Wang2025）

预设方案见 `CROSS_DATASET_PROTOCOL.md`，可行性见 `CROSS_DATASET_FEASIBILITY.md`。数据来自另一数据集，下载与摆放脚本（`scripts/xds_download.py`、`scripts/xds_place_subject.py`）及参数见这两份文档；输出 `results/xds_*.csv` 与 `results/xds_cross_day_summary.md`，不覆盖 v1 结果。


## 跨数据集留一被试重居中（Wang2025）

预设方案见 `XDS_LOSO_PROTOCOL.md`，独立运行命令为：

```bat
python scripts/xds_loso_recenter.py --subjects 1-15
```

镜像根由环境变量 `MNE_DATASETS_WANG2025_PATH` 或 `--mirror-root` 给出，位置见 `XDS_LOSO_PROTOCOL.md` 的「运行约束」。输出 `results/xds_loso_subject.csv` 与 `results/xds_loso_summary.md`，不覆盖 v1 结果。留出被试的参考均值只由自身 session "0" 的 400 条无标签协方差估计，属适应性评估；主检验为 v2b 相对未对齐基线的逐被试配对差（双侧符号翻转置换，穷举 32768）。
