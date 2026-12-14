# LaBraM 冻结探针 · 可行性页（第 0 步，只读）

状态：首次写作 2026-12-15；只读阶段——未写协议、未写脚本、未下载任何权重、未安装 torch、未新建 venv、未动 `bci` 环境；基线 commit `53de534`（分支 `v2-recentering`）；结论同日由用户确认为「不做」

性质：调研。全部核验为只读：读 Hugging Face 模型 API 与模型卡、读上游仓库的 LICENSE 与 README、读 braindecode 的 API 文档与通道插值教程。没有产出 `results/` 文件，没有改动任何既有文件，没有动 `results/*.csv`，没有动 `bci` 环境。
内部标注：`已核`（有来源，或可在本机复算）/ `待核`（需要外部确认）/ `目标`（自己定的，不是文献值）。

## 结论（定稿 2026-12-15）

**不做。** 三条理由，前两条已核，第三条是成本判断：

1. **输入规格与 v1 流水线未对齐（已核）。** LaBraM 期望 200 Hz、patch 200 采样、0.1–75 Hz 带通加 50 Hz 陷波，并且预训练在固定的 128 通道集上；v1 是 250 Hz、8–30 Hz 带通、22 通道、1001 点。要用就得重采样、改预处理、做通道映射，产出的数字与 v1 基线不可比。
2. **预训练语料不可核验，泄漏无法排除（已核到模型卡自注）。** 模型卡的训练数据表里有一行 `private:LaBraM-self-collected-EEG`（>140 名被试、62 通道、1000 Hz、342.23 小时、标注 not released），并且模型卡自己写明清单不完整、已发布 checkpoint 的确切队列未由作者确认（issue #75）。因此无法核验预训练语料是否包含 BNCI2014_001。
3. **环境与网络成本（判断，不是测量）。** `bci` 环境没有 torch，要另建 venv；权重下载在本机当前网络状态下需要 SakuraCat 增强模式（TUN）；8 GB 显存是否够未实测。

结论句式按仓库规矩取弱档：这里写的是「规格未对齐」与「无法核验」，不是「不可用」或「证明有泄漏」——泄漏既不能确认也不能排除。

## A. 仓库侧约束（已核）

1. 协议先于实现。照 `W4_3_PROTOCOL.md` / `W4_4_PROTOCOL.md` 的结构写：状态 → 问题（含解释边界）→ 固定设计 → 基线核验与输出 → 预设产物 → 运行约束。
2. 基线核验。脚本先重算未对齐基线并逐被试核对既有 CSV（容差 `1e-12`），不一致就停止且不生成结论。
3. 统计口径。检验单位是被试；配对符号翻转置换检验穷举 `2^n`；次要条件只报均值、标准差和逐被试差，不追加显著性结论；不根据结果追加模型、参考点变体或重复次数；不把 trial 当独立样本。
4. 产物与禁止。新脚本 + 新结果文件（`results/xxx_subject.csv` + `results/xxx_summary.md`）；不覆盖任何 v1 CSV 或图、不手改 `results/*.csv`、不改 `v1.0` 标签；原始数据不进 git。
5. 环境。解释器 `D:\anaconda3\envs\bci\python.exe`；数据在仓库外 `../../data`；`MPLCONFIGDIR` 指工作区 `.tmp\mpl`；MNE 会写 `%USERPROFILE%\.mne`。**不在 `bci` 里装 torch。**
6. 措辞。动词分档：只有实验设计能排除混杂时才写「说明/证明/表明」，否则写「观察到/未缩小/低于/高于」；限制句是刻意保留的，不为通顺删掉。
7. 不引用未核实的外部数字。LaBraM 的论文指标、参数量、2026 年的系统名一律不当已核；搜索摘要不算核过，必须实际读到页面。

## B. 外部核实

### B1. 已核事实

许可：

- 上游仓库 `935963004/LaBraM` 的 `LICENSE` 文件（已核，HTTP 200）：**MIT License, Copyright (c) 2024 Weibang Jiang**。
- braindecode 端口的 checkpoint `braindecode/labram-pretrained`（已核）：Hugging Face API 的 `license` 字段与模型卡 front matter 都是 `bsd-3-clause`；`library_name` 为 `braindecode`；`gated: false`；tags 含 `Labram` 与 `arxiv:2405.18765`；sha `c644177b77f70f46705897482d5e47f91bdcdc3a`；lastModified 2026-11-09；downloads 40123。
- 两处许可不同（上游 MIT、端口 BSD-3-Clause）。若将来真要做，发布时要在 `NOTICE` 里分别注明，本页只记录事实。

输入规格（上游 README 的预处理要求，已核）：

- Remove irrelevant channels；Bandpass **0.1–75 Hz**；Notch **50 Hz**；Resample to **200 Hz**。
- 预训练模型名 `labram_base_patch200_1600_8k_vocab`；微调示例为 `--model labram_base_patch200_200 --finetune ./checkpoints/labram-base.pth`。

通道（braindecode 文档，已核）：

- braindecode 的 `Labram` API 文档 meta 描述写「5.8M parameters at 200 Hz」；输入形状 `(batch, n_chans, n_times)`。
- `forward` 支持传 `ch_names`，按 `LABRAM_CHANNEL_ORDER` 大小写不敏感匹配；传 `None` 时输入必须已是 canonical 顺序；缺失通道的 token 输出为零。
- `channel_strategy` 选项有 native / exact / zero / nearest / idw / spline / field / source / region / wiener / latent；`on_non_divisible` 默认 pad。
- 通道插值教程写明「Labram was pretrained on a fixed **128-channel set**」；原生 `Labram` 在 `chs_info` 不匹配时报 `Labram chs_info does not match LABRAM_CHANNEL_ORDER (got 22 of 128). Pass ch_names to forward() per batch, or use InterpolatedLaBraM.`；`Interpolated*` 系列在文档里标为 experimental；插值矩阵形状 `(128, 22)`。

预训练语料（模型卡，已核）：

- 训练数据表含 `private:LaBraM-self-collected-EEG`：>140 subjects、62 ch、1000 Hz、342.23 h、not released。
- 模型卡自注：清单不完整，已发布 checkpoint 的确切队列未由作者确认（issue #75）。

v1 流水线现状（已核，来自本仓库既有脚本与结果）：

- 250 Hz、8–30 Hz 带通、22 通道、每 trial 1001 点（paradigm `tmin=0.0` / `tmax=4.0`，dataset interval `[2, 6]`）。

### B2. 规格对照

| 项 | v1 流水线 | LaBraM 期望 | 是否对齐 |
|---|---|---|---|
| 采样率 | 250 Hz | 200 Hz | 否，需重采样 |
| patch 长度 | 不适用 | 200 采样 | — |
| 带通 | 8–30 Hz | 0.1–75 Hz | 否，预处理要改 |
| 陷波 | 未做 | 50 Hz | 否，预处理要改 |
| 通道数 | 22 | 固定 128 通道集 | 否，缺 106 个 |
| 参数量 | 传统方法，无预训练模型 | 5.8M（braindecode 文档 meta） | — |

算术推算（未实测）：v1 的 4 秒窗口在 200 Hz 下是 800 点，正好是 4 个 200 采样 patch，`on_non_divisible` 的 pad 不需要触发。这只是算术，不是测量。

### B3. 待核

- `braindecode/models/labram.py` 源文件未读到（`raw.githubusercontent.com` 返回 404），`LABRAM_CHANNEL_ORDER` 的常量本身未直接核到；上面关于通道的结论来自 braindecode 的 API 文档与插值教程，不是源码。
- Hugging Face 页面上的「Model size 5.82M params」只在搜索摘要里出现，未自行核到；本页只写 braindecode 文档 meta 的 5.8M。
- 8 GB 显存（`NVIDIA GeForce RTX 4060 Laptop GPU`，8188 MiB）是否够跑冻结探针，**未实测**。只能从 5.8M 参数量推断冻结探针很轻，这不构成已核结论。
- 预训练语料是否包含 BNCI2014_001：**无法核验**（模型卡自注队列未确认）。这一条不是「待核」，而是「当前无法核」。
- 权重未下载，因此本机能否实际加载 checkpoint 未验证。

### B4. 来源

- Hugging Face 模型 API: https://huggingface.co/api/models/braindecode/labram-pretrained
- 模型卡: https://huggingface.co/braindecode/labram-pretrained
- 上游 LICENSE: https://raw.githubusercontent.com/935963004/LaBraM/main/LICENSE
- 上游 README: https://raw.githubusercontent.com/935963004/LaBraM/main/README.md
- braindecode Labram API: https://braindecode.org/stable/generated/braindecode.models.Labram.html
- braindecode 通道插值教程: https://braindecode.org/stable/auto_examples/transfer_learning/plot_labram_channel_interpolation.html

## C. 对计划的影响

1. EEGNet 维持「不做」。按既定约定，唯一翻转条件是 LaBraM 探针启动时同批预注册；本页结论为不做，所以这条不变。
2. 若将来改做，v1 的 7 个 CSV 与既有图都不动；探针结果与 v1 基线不可直接相减，协议里要写死这一点。
3. 若将来改做，环境是另建 venv（不在 `bci` 里装 torch），权重与数据落在仓库外；发布时 `NOTICE` 要分别注明上游 MIT 与端口 BSD-3-Clause。

## D. 若改做，协议里必须先解决的前置项

1. 输入改造写死：250 Hz → 200 Hz 重采样；带通口径二选一并明确声明（保留 v1 的 8–30 Hz，或改到 LaBraM 的 0.1–75 Hz + 50 Hz 陷波）；两套口径若都跑，列为两个条件，不相减。
2. 通道映射写死：传 `ch_names` 取 22 通道子集（缺失通道 token 为零），或用 `InterpolatedLaBraM`（文档标 experimental，插值矩阵 `(128, 22)`）。二选一，不混用。
3. 可比性声明：若要与 v1 对比，需在同一新环境里复跑 v1 基线并另存新文件，不覆盖现有 CSV。
4. 泄漏声明：预训练队列不可核验，结论句只能用「观察到」一档，且必须在报告里保留这句限制。
5. 统计口径照旧：单位是被试；符号翻转穷举 `2^n`；次要条件只作描述性。
6. 时限：探针限时；到期跑不出可逐项核对的基线就停，并按「不做」写进报告。

## E. 本页不包含

- 本页只做可行性核验，不含任何实验结果，没有 `results/` 产物。
- 没有安装任何包、没有新建 venv、没有下载任何权重或数据。
- 没有引用未核实的外部论文数字（LaBraM 的论文指标一律不写）。
- 没有写协议、没有写脚本。结论已于 2026-12-15 由用户确认为「不做」；本页不再更新，除非翻转条件成立（即探针启动时同批预注册）。
