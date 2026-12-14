# 跨数据集核验 · 可行性页（第 0 步）

状态：首次写作 2026-12-10；同日第二版（补入源码级核验）；第三版 2026-12-11（补入一级/二级冒烟实测与本机网络约束）；第四版 2026-12-11（关闭 B3 ③：15 名被试 × 2 个 session 已在 `.mat` 层面确认）；基线 commit `c319d74`（分支 `v2-recentering`）

性质：调研 + 执行验证。冒烟是只读测量：读本机已安装包的源码、读 `%TEMP%` 下已下载的 4 个 `.mat`；没有产出 `results/` 文件，没有改动任何既有文件，没有动 `results/*.csv`，没有动 `bci` 环境。前两版的核验全部只读（读网页、读源码），没有安装任何东西；冒烟另建了独立 venv（见 E 节），没有升级 `bci` 里的任何包。
内部标注：`已核`（有来源，或可在本机复算）/ `待核`（需要外部确认）/ `目标`（自己定的，不是文献值）。

## 结论

同任务（left_hand / right_hand / feet / tongue 四类）候选：在 EEGDash 镜像的 32 个 MI 数据集里（类别列已逐行核），除基准本身 `BNCI2014_001` 外只有 `Wang2025`（ZJU-MI-EEG 的 MI4 子集）；MOABB 其余 74 个 MI 数据集未逐一核验。本仓库 pin 的 `moabb==1.7.2` 里没有它的加载器（已核），加载器在 commit `555d14a`（源码标 `versionadded:: 1.8`），而 PyPI 最新仍是 `1.7.2`。许可（ODC-By 1.0）、通道对齐（2a 的 22 个电极全部在 Wang2025 的 62 通道里）、run→session 映射、dataset interval 都已经核到源码级。所以方案 A（另建环境装 commit `555d14a`）的前置条件已齐；冒烟（E 节）已通过。B3 ③ 已关闭：15 名被试 × 2 个 session 已在 `.mat` 层面确认（见 B3 第 3 条）。协议（`CROSS_DATASET_PROTOCOL.md`）与实现（`scripts/xds_*.py`）已落地，跨数据集核验已于 2026-12-11 跑完，未观察到差异（主对比 +0.0018、p = 0.9512；见 `results/xds_cross_day_summary.md`）。

## A. 仓库侧约束（已核）

1. 协议先于实现。照 `V2_PROTOCOL.md` / `V2B_PROTOCOL.md` 的结构写：状态（首次运行前固定 + 基线 commit）→ 问题（含解释边界）→ 固定设计（被试、数据、预处理、模型、主比较、次要比较）→ 基线核验与输出 → 预设产物 → 运行约束。
2. 基线核验。脚本先重算未对齐基线并逐被试核对既有 CSV（v2/v2b 核对的是 `results/w4_loso.csv`，容差 `1e-12`），不一致就停止且不生成结论。
3. 统计口径。检验单位是被试；配对符号翻转置换检验穷举 `2^n`；次要条件只报均值、标准差和逐被试差，不追加显著性结论；不根据结果追加模型、参考点变体或重复次数；不把 trial 当独立样本。
4. 产物与禁止。新脚本 + 新结果文件（`results/xxx_subject.csv` + `results/xxx_summary.md`）；不覆盖任何 v1 CSV 或图、不手改 `results/*.csv`、不改 `v1.0` 标签；原始数据不进 git。
5. 环境。解释器 `D:\anaconda3\envs\bci\python.exe`；数据在仓库外 `../../data`；`MPLCONFIGDIR` 指工作区 `.tmp\mpl`；MNE 会写 `%USERPROFILE%\.mne`。
6. 措辞。动词分档：只有实验设计能排除混杂时才写「说明/证明/表明」，否则写「观察到/未缩小/低于/高于」；限制句是刻意保留的，不为通顺删掉。
7. 内部交接地图只在里程碑更新（过程文件，不随本快照发布）。它与 HEAD 的对应关系属开发期记录，本页不顺手改。

## B. 外部核实

### B1. 候选数据集

| 数据集 | 类别 | 被试 / session | 通道 @ 采样率 | 许可 | 能否当同任务外部验证 |
|---|---|---|---|---|---|
| BNCI2014_001（当前基准） | left / right / feet / tongue | 9 / 2 | 22 EEG @ 250 Hz | CC BY-ND 4.0 | 基准本身 |
| Wang2025（ZJU-MI-EEG / MI4） | left / right / tongue / feet | 15 / 2（两天） | 62 @ 256 Hz，4.0 s trial | ODC-By 1.0（上游仓库声明） | 镜像 32 个里唯一同四类候选；加载器在 commit `555d14a`，1.7.2 没有 |
| Schirrmeister2017 | right / left / rest / feet | 14 / 1 | 128 @ 500 Hz | CC BY 4.0 | 否：第四类是 rest |
| Zhou2020 | left / right / feet / idle | 20 / 7 | 41 或 26 EEG @ 500 Hz | CC BY 4.0 | 否：第四类是 idle |
| Weibo2014 | 7 类（3 简单 + 复合） | 10 / 1 | 60 @ 200 Hz | CC0 1.0 | 否：无 tongue |
| PhysionetMI | 5 类（含 rest） | 109 / 1 | 64 @ 160 Hz | ODC-By 1.0 | 否 |
| BNCI2014_004（2b） | left / right | 9 / 5 | 3 EEG @ 250 Hz | CC BY-ND 4.0 | 否：两类 |
| Yang2025 | 2C 或 3C（left / right / foot-hooking） | 51 或 11 / 3 | 59 EEG @ 1000 Hz | CC BY 4.0 | 否 |

本表是摘录，不是核验范围。已核范围是 EEGDash 镜像总表的 32 行（类别列逐行核过：含 tongue 的只有第 1 行 BNCI2014_001 和第 28 行 Wang2025）。`Schirrmeister2017` 不在镜像里，是单独从 MOABB 文档页核的。镜像 README 写明 MOABB 共 106 个 MI 数据集，其中 9 个脚本抓不到、且都不在镜像里；其余 74 个未逐一核验。

### B2. 已核事实

- 本机 `moabb` 版本是 `1.7.2`（与 `requirements.txt` 一致）；本机 `mne` 是 `1.13.2`、`numpy` 是 `2.5.5`。
- 在已安装的 `moabb/datasets/` 里检索 `tongue`，只命中 `bnci/bnci_2014.py` 的 `BNCI2014_001`（第 248–555 行）以及通用的 `base.py` / `metadata/schema.py`；整个 moabb 包里检索不到 `Wang2025`。
- MOABB 文档页显示 `Wang2025` 的源码位于 `develop` 分支的 `moabb/datasets/wang2025.py`。
- `Wang2025` 的结构（MOABB 文档页）：15 名健康被试，两天映射为 2 个 session；每天一个 240 trial 校准 run 加一个 160 trial 在线反馈 run；每类每 session 100 trial；发布把每个 trial 存成 cue 前后 −1 到 4 s 的窗口，`EEG_data` 形状为 62×1280×n_trials，单位 µV，整数标签。
- 许可：`odc-by`（ODC-By 1.0），四处一致——Hugging Face API 的 `license` 字段、上游 README front matter、EEGDash 镜像总表第 28 行、加载器 `METADATA` 的 `documentation.license`。
- 加载器版本：commit `555d14a` 的 `moabb/datasets/wang2025.py` 源码标 `.. versionadded:: 1.8`；EEGDash README 写「to be released as 1.8.0」，并写明只有 8 Oct 之前镜像的 18 个数据集能用 1.7 加载；PyPI 最新仍是 `1.7.2`。
- 通道：`wang2025.py` 写死 62 通道名单（`CHANNELS`）；仓库自己的 2a 电极名单在 `scripts/w1_4_plots.py:74-75`（22 个）。按名称比对（大小写归一），2a 的 22 个电极在 62 通道里缺 0 个。上游 `MI4/62channels_gNautilus.ced` 的标签与加载器名单一致。
- montage：加载器不用 `.ced` 的坐标，它 `set_montage(make_standard_montage("colin27_1005"), on_missing="ignore")`。CSP / MDM / 切空间只用协方差矩阵，不用电极位置，所以这一点对它们无影响。
- run→session：`_get_single_subject_data` 返回 `{day: {"0calibration": Raw, "1feedback": Raw}}`；`sessions_per_subject=2`、`runs_per_session=2`；`data_path` 顺序是 `s1_calibration` / `s1_feedback` / `s2_calibration` / `s2_feedback`。一天 = 一个 session，内含校准与反馈两个 run。
- interval：Wang2025 的 `interval=[0, 4 - 1/256]`；2a（`BNCI2014_001`）的 `interval=[2, 6]`（`bnci_2014.py:521`）。本机 `moabb/paradigms/base.py:627-631` 是 `tmin = self.tmin + dataset.interval[0]`、`tmax = self.tmax + dataset.interval[0]`（`tmax` 为 None 时才用 `dataset.interval[1]`）。
- 下载：加载器的 `data_path` 直接从 `https://huggingface.co/datasets/Jiaheng-Wang/ZJU-MI-EEG/resolve/main/MI4/sub-NN/s{day}_{kind}.mat` 拉，走 pooch。本机 `moabb/datasets/download.py:169` 确认读 `MNE_DATASETS_{sign}_PATH`，所以可以用 EEGDash 镜像 + `snapshot_download` 绕开 pooch。

### B3. 待核

- ~~本机能否装上 commit `555d14a` 并读出真实 `.mat`~~ → **已核（15 名被试）**：独立 venv 装上 commit `555d14a`（`moabb 1.8.0`），`Wang2025().get_data(subjects=[n])` 读出真实 `.mat`；sub-01 的形状、标签、点数见 E 节二级，15 名被试的完整核验见本节第 3 条。
- MOABB 完整 106 个 MI 清单里，是否还有含 tongue 的四类数据集。
- ~~Wang2025 的实际被试数与 session 数~~ → **已核（B3 ③ 已关闭）**：15 名被试在 `.mat` 层面确认 15 × 2（每被试 2 个 session、4 个 run，形状 (62,1280,240)/(62,1280,160)，事件数 240/160/240/160，每类 60/40，网络请求 0 次），证据 `results/xds_dataset_check.csv`（commit `c959310`）。这只证明「数据能读、流水线能跑」，不证明「跨数据集结论成立」；结论见 `results/xds_cross_day_summary.md`（commit `7b1de34`）：主对比 +0.0018，p = 0.9512，未观察到差异；三对排序方向与 2a 一致，量级未复现。

### B4. 来源

- MOABB BNCI2014_001: https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_001.html
- MOABB Wang2025: https://moabb.neurotechx.com/docs/generated/moabb.datasets.Wang2025.html
- MOABB Schirrmeister2017: https://moabb.neurotechx.com/docs/generated/moabb.datasets.Schirrmeister2017.html
- EEGDash 运动想象数据集总表: https://huggingface.co/datasets/EEGDash/eeg-mi-datasets
- 上游数据集页: https://huggingface.co/datasets/Jiaheng-Wang/ZJU-MI-EEG
- 上游 MI4 说明: https://huggingface.co/datasets/Jiaheng-Wang/ZJU-MI-EEG/blob/main/MI4/README.md
- moabb commit 555d14a 的加载器源码: https://raw.githubusercontent.com/NeuroTechX/moabb/555d14aebc1f1175e8476faeebabbfcafc522aba/moabb/datasets/wang2025.py
- PyPI moabb: https://pypi.org/project/moabb/
- Zhou2020 重打包记录: https://zenodo.org/records/18988317
- Weibo2014 摘要: https://huggingface.co/datasets/EEGDash/nm000146

## C. 对计划的影响

1. 「先跑两周」的前提不成立。要先解决加载器，这是第 0 步真正的决策点。
2. 不能在 `bci` 环境里升级 moabb：v1 的 7 个 CSV 与已核验环境都依赖 pinned 版本，升级有让 v1 数字漂移的风险。要升级就另建环境，新结果另存。追加一条：跨数据集结果与 v1 结果会跑在不同依赖栈上，可比性必须在协议里写明；如果为了可比性在新环境里复跑 v1，会得到不同数字，那份结果要另存，不覆盖现有 7 个 CSV。
3. 备选是自写 loader 直接读 MI4 的 `.mat`，但要按仓库规矩先写协议，并在实现前核对标签映射与事件对齐。
4. 通道对齐：2a 的 22 个电极在 Wang2025 的 62 通道里全部存在，按名称选 22 个即可，不需要取交集。协议里要写明这是按名称选通道，电极位置来自 `colin27_1005` 标准 montage，不是 2a 的原始位置。
5. 采样率：256 Hz 对 250 Hz，4 秒窗口的样本数不同（1024 对 1001）。流水线需要小改，不能直接套。
6. 2a（`BNCI2014_001`）是 CC BY-ND 4.0。EEGDash README 的原话是「A filtered or epoched copy of them may not be distributed」。这条限制的是数据及其修改副本的分发，不涉及结果数字；仓库现有的「原始数据不进 git」不冲突，但公开发布时 release 只能放代码与结果数字，不能放 2a 的 filtered / epoched 派生数据。

### C1. 实现约束（不是可行性风险）

1. 不能照抄 v1 的 `tmax=4.0`。Wang2025 必须用 dataset interval 切：paradigm 的 `tmax` 传 `None`，或显式传 `4 - 1/256`。
2. 否则会切到第 1025 点——那已经是下一个 trial 的第一个采样点（−1 s）；每个 run 的最后一个 trial 还会因为越界被 MNE 丢掉。Wang2025 的 trial 存的是 −1 到 4 s（1280 点），cue 在第 256 点，cue 之后只有 1024 个采样点。
3. 这属于「同一条流水线原样复用」的破口，不是环境问题。协议里要写死，代码里要断言点数为 1024。

2a 侧为什么没事：2a 的 `interval=[2, 6]`，v1 的 `tmin=0.0 / tmax=4.0` 经 `base.py:627-631` 换算后正好是 `[2.0, 6.0]`，等于 interval 全宽，250 Hz 下 1001 点，与仓库记录一致。第 2 条的两句（1025 点越界、末 trial 被丢）已由冒烟二级实测确认：`tmax=4.0` 切 1025 点，其末采样与下一个 trial 的第 1 个采样点逐点相同（差 0.0）；每个 run 掉 1 个 trial（`TOO_SHORT`），共 4 个，796/800；`tmax=None` 切 1024 点，800/800 全部保留。

## D. 失败时的报告写法（写进第 0 步）

- 外部验证不成立时，只写「在 X 上未复现 2a 的排序」，用「观察到 / 未复现」，不用「证明 / 说明」。
- 同步改内部交付物清单第三节（过程文件，不随本快照发布）「状态与已知限制」里的「未做但已声明」条目（该条目已在 2026-12-11 按本节执行），不能一边写未做、一边在报告里写已验证。
- 英文版与 `report_zh.md` 的限制句同源，不能各写一套。
- DOI 早于英文报告定稿：清理 → 建远端 → release → Zenodo DOI → 英文报告（引 DOI）→ 再发带报告的 release。
- 公开发布清单：release 只放代码与结果数字，不放 2a 的 filtered / epoched 派生数据（CC BY-ND 4.0，见 C 节第 6 条）。

## E. 冒烟（执行验证；2026-12-11 已执行）

环境（实测）：`python -m venv`，不加 `--system-site-packages`——加了会把 bci 的 mne 1.13.2 带进去，冒烟就失去意义。venv 建在 `%TEMP%\xds-smoke`，仓库外、平台临时区可写、不进 git status。实际装成：Python 3.12.14、`moabb 1.8.0`（commit `555d14a` 的源码包本地安装）、`mne 1.13.2`（PyPI 独立安装，未继承 `bci`）、`numpy 2.5.5`、`pandas 3.1.2`、`scikit-learn 1.10.0`、`scipy 1.18.1`、`pyriemann 0.12`、`pooch 1.9.0`、`huggingface_hub 2.6.0`、`hf-xet 1.8.2`。`bci` 环境未被触碰。

安装路径（实测）：`git clone github.com` 三次失败（重置 / 重置 / 连接超时），git 不读 Windows 系统代理；改用 `codeload.github.com` 的 tarball（`curl` 下载到本地文件，再 `pip install <本地文件>`）。直接把 URL 交给 `pip install` 会 `SSLCertVerificationError: unable to get issuer certificate`，重试 5 次全失败。

退路（本次未使用）：若沙箱拒绝写该目录，再退到仓库 `.tmp\`。注意仓库现在的 `.gitignore` 里没有 `.tmp/`（只有 `__pycache__/`、`*.py[cod]`、`data/`、`scripts/data/`、`scripts/results/`、`scripts/figs/`、`memory/`、`*.zip`），所以走退路时必须先删干净再提交；要不要把 `.tmp/` 加进 `.gitignore` 是文件改动，另行决定。

### E1. 一级（不下载任何数据）——已通过

- `from moabb.datasets import Wang2025` 成功。
- `dataset.interval` 实测为 `[0, 3.99609375]`（= `[0, 4 - 1/256]`）。
- 用 `scripts/w1_4_plots.py:74-75` 的 22 个 2a 电极名比对，缺失数为 0。
- 未下载任何数据（未调 `data_path`）。

一级顺带读到的元数据（加载器声明值，不是数据层面确认）：`moabb 1.8.0`、15 被试、sessions 2 / runs 2、license `ODC-BY`、`sampling_rate` 256.0、四个 `class_labels`、`CHANNELS` 62、`SFREQ` 256.0、`CUE_OFFSET` 256、`EVENT_ID {left_hand:1, right_hand:2, tongue:3, feet:4}`、`RUN_KEYS ('0calibration','1feedback')`、`WANG2025_BASE_URL = https://huggingface.co/datasets/Jiaheng-Wang/ZJU-MI-EEG/resolve/main/MI4`。

### E2. 二级（只下 `MI4/sub-01`）——已通过

数据：`snapshot_download(allow_patterns=["MI4/sub-01/*"])` 落盘 `%TEMP%\xds-smoke\data`，4 个 `.mat` 共 253,956,256 字节，22 秒下载完成。

本地布局（必须按 URL 派生，不含主机名）：`<MNE_DATASETS_WANG2025_PATH>/MNE-wang2025-data/datasets/Jiaheng-Wang/ZJU-MI-EEG/resolve/main/MI4/sub-01/*.mat`。摆放用硬链接，未额外占盘。布局正确时 moabb 零网络请求（拦截 `requests.adapters.HTTPAdapter.send` 与 `urllib.request.urlopen`，记录 0 次；pooch 只做本地哈希校验）。布局不对时是否会重新下载，未测。

五个数：

1. `.mat` 形状：`s1_calibration` / `s2_calibration` = `EEG_data (62, 1280, 240)` float32 + `labels (240,)`；`s1_feedback` / `s2_feedback` = `(62, 1280, 160)` + `labels (160,)`。
2. 每 run 事件数 240 / 160 / 240 / 160，类别均衡（calibration 每类 60，feedback 每类 40），事件间隔恒为 1280 点、无缺口。丢 trial：`tmax=None` 丢 0 个；`tmax=4.0` 每个 run 丢 1 个（共 4 个，原因 `TOO_SHORT`）。
3. `raw.info['sfreq']` = 256.0，四个 run 一致；63 通道 = 62 EEG + `STI 014`；montage 已应用（dig 65 点）。
4. `tmax=4.0` 切 1025 点（796/800）；`tmax=None` 切 1024 点（800/800）。逐点对照：1025 点的末采样与下一个 trial 的第 1 个采样点差 0.0（与本 trial 末点差 1.1e-4）；1024 点的末采样与本 trial 第 1280 点差 0.0。
5. 22 个 2a 电极在真实 raw 里按名称（大小写归一）比对，缺失 0 个。

二级顺带核到的事实：

- session 键是 `"0"` / `"1"`（不是 `"1"` / `"2"`），被试键是 int `1`。数值对照确认 session `"0"` 对应 `s1_*` 文件（与 `s1_calibration` 差 0.0，与 `s2_calibration` 差 2.7e-5）。
- raw annotation：calibration 479 条、feedback 319 条 = 239 / 159 条零时长 `EDGE boundary` + 240 / 160 条类别名（由 `preprocessing.py` 的 `SetRawAnnotations` 从 stim 通道生成）。`reject_by_annotation=True` 下 `EDGE boundary` 未拒掉任何 epoch；两种 tmax 的丢试次原因都只有 `TOO_SHORT`。
- sub-01 合计 800 trial、每类 200，与加载器 `METADATA.trials_per_class` 一致（仅 sub-01）。

测量陷阱：`mne.Epochs(preload=False)` 的 `drop_log` 全为空，会误报「全部保留」；同一 raw 改 `preload=True` 才出现 `TOO_SHORT`。判断有没有 trial 被丢，不能用不 preload 的 `drop_log`。

通道陷阱：走 `paradigm.get_data` 时 stim 通道已被 MNE 排除（实测 `X` 为 62 通道）。任何绕过 paradigm 直接吃 raw 的路径（自建 epoching、`return_raws=True`、`raw.get_data()`、直接对 raw 算协方差）必须先 `pick_types(eeg=True)` 并断言通道数（Wang2025 为 62，按名称选 22 电极后为 22），否则协方差会混进 `STI 014` 变成 63 维。走 paradigm 的路径也应断言 `X.shape[1] == 22`。

通道顺序：`MotorImagery(channels=<list>)` 按传入顺序选通道（`preprocessing.py` 的 `RawToEpochs.transform` 用 `mne.pick_channels(available_channels, include=self.channels, ordered=True)`）。实测传反序的 22 名单，`X.info['ch_names']` 与请求顺序逐项相等。

### E3. 网络前提（本机当前网络状态，不是数据集属性）

- `huggingface.co` 在规则模式下不可达（20 秒超时）；必须开 SakuraCat 的「增强模式」（TUN，出现 `tun0 / sing-tun`）才通。
- 系统代理 `http://127.0.0.1:12450` 对 HTTPS 全部 schannel 握手失败；curl 默认结果与 `--noproxy "*"` 完全一致（curl 默认直连）；git 无任何代理配置。
- 全局模式 VPN 不可用：github.com 与 zenodo.org 从 200 变 000，HF 仍 000。
- 被测端点（增强模式开启后）：HF API 200（1.48 s）；真实 `.ced` Range GET 206（1024 字节）；真实 `.mat`（LFS）Range GET 206（1024 字节，3.65 s），最终 URL 为 `https://us.aws.cdn.hf.co/xet-bridge-us/…`——这份仓库的 LFS 走 Xet bridge，**不是** `cdn-lfs.huggingface.co`；github / zenodo / pypi 全 200。

失败分类（本次未触发）：网络 / 代理问题 → A 和 B 都卡（数据来源相同），先解决网络；pip 解析冲突或要求更新 mne → 在 throwaway venv 里继续解，不动 bci，仍属 A；类不存在或 import 报错 → 才谈 B。第三条路是等 1.8.0（PyPI 现在还是 1.7.2），那样协议里能写 `moabb==1.8.0` 这种可复现的 pin，而不是一个 commit hash。

## F. 本页不包含

- 本页只做可行性与冒烟，本身不含实验结果；跨数据集核验的结果由 `CROSS_DATASET_PROTOCOL.md` 与 `scripts/xds_*.py` 产出，见 `results/xds_*`（2026-12-11）。
- 没有引用未核实的外部论文数字（LaBraM 参数量、2026 年系统名等一律不写）。
- 跨数据集核验已于 2026-12-11 跑完，未观察到差异（主对比 +0.0018、p = 0.9512；三对排序方向与 2a 一致，量级未复现），不再属于「未做但已声明」。
- 冒烟已于 2026-12-11 执行（见 E 节）；跨数据集核验的协议、实现与结果也在 2026-12-11 完成（见 B3 第 3 条与 `results/xds_cross_day_summary.md`）。
