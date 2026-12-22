# 跨数据集 LOSO 重居中：在 Wang2025 上检验 v2b 的干预效应是否同向

状态：首次运行前固定（2026-12-18）  
基线：`5020ac3`（分支 `v2-recentering`）；前置为 `CROSS_DATASET_PROTOCOL.md`（2026-12-11 已跑完的同一人跨天核验）与 `V2_PROTOCOL.md` / `V2B_PROTOCOL.md`（2a 上的定义）

## 问题

在 Wang2025（ZJU-MI-EEG / MI4）上，用与 2a 相同的重居中定义、切空间+LR 模型和留一被试（LOSO）划分，「留出被试用自身无标签校准段重居中」（v2b）相对未对齐基线的逐被试配对差，是否与 2a 上观察到的方向一致？

解释边界：本实验只报告该干预与结果的关联。2a 上 v2b 的配对差为 +0.0783 ± 0.0575（7/9 提高，p = 0.0156），因此无论 Wang2025 上结果如何，都不写成「复现」「证明」或「说明」，只写「观察到……方向一致 / 未复现」。不与 2a 的绝对值比较。

## 固定设计

- 被试：Wang2025 的 15 名被试（1–15），全部保留，不剔除异常被试。
- 数据与通道：与 `CROSS_DATASET_PROTOCOL.md` 完全同口径——`MI4/sub-NN`，每天两个 run（`0calibration` 240 + `1feedback` 160），两天映射为 session `"0"` / `"1"`；按名称从 62 通道里选 2a 的 22 个电极，顺序以 `config/channel_order_2a.json` 为准，每个被试断言 `X.info["ch_names"]` 与该文件逐项相等、`X.shape[1] == 22`、`X.shape[2] == 1024`；禁止 `tmax=4.0`。载入代码必须与 `scripts/xds_cross_day.py` 同一条路径，不另写一份。
- 预处理：8–30 Hz 带通；协方差 `Covariances(estimator="lwf")`；随机种子 42。
- 模型：仅 `TangentSpace(metric="riemann")` + `LogisticRegression(max_iter=2000, random_state=42)`。本实验不含 CSP，因此不选 k，也不读 `results/xds_select_k_subject.csv`。
- 主比较（主分析）：其余 14 名被试的 session `"0"` 训练，留出被试的 session `"1"` 测试；训练与测试各 400 条（cal 240 + fb 160 混合）。
- 基线：未对齐切空间+LR。训练集为 14 名被试 session `"0"` 的全部协方差，参考点由该训练集估计；留出被试不做任何变换。
- v2b（主检验条件）：源被试分别用各自 session `"0"` 的全部无标签协方差估计黎曼均值并重居中；留出被试只使用其 session `"0"` 的 400 条无标签协方差估计 `R_cal`，固定 `A_cal = R_cal^(-1/2)`，把 `A_cal C A_cal^T` 用于其 session `"1"` 预测。禁止用 session `"1"` 的协方差估计参考均值，禁止目标标签参与任何变换或选择；训练时仍排除整个留出被试，其 session `"0"` 只作无标签校准数据，不进入有标签训练集。
- v2（次要描述条件）：源被试同上；留出被试的参考均值由其 session `"1"` 的全部无标签协方差估计（直推式）。只作描述性报告，不做检验。
- 次要分析（副分析）：两侧都只取 `0calibration`（240 → 240），基线、v2b、v2 各自重算；训练被试的重居中参考与留出被试的校准段必须同为 240 口径。只报均值、标准差与逐被试数，不做显著性检验。
- 不做：不运行「留出被试 session `"0"` 当测试」的条件（该 session 同时是 v2b 的校准段，会重叠；2a 的 `V2B_PROTOCOL.md` 同样不跑）；不做 2a→Wang2025 的模型迁移；不根据结果追加模型、参考点变体或重复次数。
- 主检验：对 15 名被试的 `v2b − baseline` 逐被试配对差做双侧符号翻转置换检验，穷举全部 `2^15 = 32768` 种符号组合；检验单位是被试，不把 trial 当独立样本。统计量与 p 写死：`d_i = acc_v2b,i − acc_base,i`，`T = mean(d_i)`，`p = #{|T*| ≥ |T_obs| − 1e-12} / 32768`，`T*` 遍历全部 32768 种符号组合并含观测本身；实现直接调用 `scripts/xds_cross_day.py` 的 `sign_flip_p`，与 2a `scripts/v2b_calibration_recenter.py` 的 `paired_sign_flip_p` 同口径。
- 方向只作预期：`mean(d) > 0` 是预期，不是通过条件；无论结果方向如何均完整报告（与 `V2B_PROTOCOL.md` 的解释边界同源）。
- `v2b − v2` 与 `v2 − baseline` 只作描述性，不追加第二个显著性结论。

## 基线核验与输出

- 预检 A（环境与数据锚点）：用本次载入的协方差重算「同一人跨天」切空间准确率（各自 session `"0"` 训练、session `"1"` 测试），逐被试与 `results/xds_cross_day_subject.csv` 的 `ts_cross` 列比对，容差 `1e-12`；不一致即停止，不写任何新结果文件。这一条用来确认环境与预处理和 2026-12-11 那次完全一致。模型管线必须直接调用 `scripts/xds_cross_day.py` 的 `make_ts()`（即 `TangentSpace(metric="riemann")` + `LogisticRegression(max_iter=2000, random_state=42)`），协方差按同一写法（`Covariances(estimator="lwf")`，训练段 `fit_transform`、测试段 `transform`），载入走 `scripts/xds_select_k.py` 的 `load_subject`；不另写一套管线。否则预检失败时无法区分「环境变了」与「管线写了两套」。
- 预检 B（LOSO 基线的两条独立路径）：路径 A 用 `Pipeline([TangentSpace, LogisticRegression])`；路径 B 不经 `TangentSpace` 估计器，显式用 `mean_covariance(..., metric="riemann")` 求参考点、`pyriemann.tangentspace.tangent_space` 投影，再单独拟合 `LogisticRegression(max_iter=2000, random_state=42)`。两条路径的 15 个逐被试基线准确率必须一致（容差 `1e-12`），不一致即停止。Wang2025 的 LOSO 基线没有既有 CSV 可对，因此用这两条路径互校代替「与旧 CSV 比对」。
- 断言：每一折的训练集不含留出被试的任何试次（含其 session `"0"` 与 session `"1"`）；留出被试的标签不参与任何变换、参考均值或选择。任一断言不通过立即停止并报出被试号、断言名、期望值与实际值；不跳过该被试、不放宽断言、不写结论文件（已写出的半成品要删除）。
- 主结果：15 名被试 × {基线, v2b, v2} 的逐被试准确率、组均值与标准差，以及 `v2b − baseline`、`v2b − v2`、`v2 − baseline` 的逐被试差与组均值。
- 主检验输出：`v2b − baseline` 的组均值、双侧符号翻转置换 p（穷举 32768）、提高 / 降低 / 不变人数。
- 副分析输出：cal-only 条件下的同结构结果，只作描述性。
- 不覆盖任何既有 CSV 或图、不手改 `results/*.csv`、不改 `v1.0` 标签。

## 预设产物

- `scripts/xds_loso_recenter.py`
- `results/xds_loso_subject.csv`（逐被试，含主分析与副分析）
- `results/xds_loso_summary.md`（必须记录环境指纹：`moabb` 版本与源码 commit 与 sha256、`mne` 版本、Python 版本、`config/channel_order_2a.json` 的 sha256、本次实际读入的数据文件总字节数、网络请求 0 次）
- 新脚本按 `scripts/xds_cross_day.py` 的既有做法 import `xds_place_subject`（网络拦截与失败即停）、`xds_select_k`（载入、断言与通道契约）和 `xds_cross_day`（`make_ts` 与 `sign_flip_p`），不复制粘贴这些实现。

## 顺序

- 先把本协议与内部逐周记录的待办同一次提交（过程文件，不随本快照发布），提交后再写脚本、跑；跑完先从 CSV 重算，再写 summary。顺序反了就构成事后选终点。
- summary 里的每个数字都必须能由 `results/xds_loso_subject.csv` 重算得到；写完独立回 CSV 重算一遍再提交。

## 运行约束

- 环境：独立 venv（不加 `--system-site-packages`），`moabb 1.8.0`（commit `555d14a` 源码包，sha256 `48940a0b2fbe8ab3e2a14af4a606c012bfc8342cdfcc026215f87efa37f25e10`）、`mne 1.13.2`、`numpy 2.5.5`、`scipy 1.18.1`、`pandas 3.1.2`、`scikit-learn 1.10.0`、`pyriemann 0.12`、Python 3.12.14 与 `huggingface_hub 2.8.0`（moabb 1.8.0 不声明它，`scripts/xds_download.py` 需要，必须单独装）；不动 `bci` 环境，不升级 `bci` 里的 moabb。
- 目录（2026-12-18 起改）：venv、原始数据、镜像根与日志都放在仓库外的固定目录（`xds\` 下的 `venv\`、`data\`、`moabb-data\`、`logs\`、`src\`），不再用 `%TEMP%\xds-smoke`——2026-12-17 该目录下的 venv 与 15 人数据被清空（只剩 3385 个空目录），说明放 `%TEMP%` 的实验资产不可靠。`MNE_DATASETS_WANG2025_PATH` 指向 `xds\moabb-data`，该目录必须预先存在（mne 的 `_get_path` 在目录不存在时报「MNE_DATA」，与真实原因不对应）。
- 网络：数据源与 PyPI 在本机只有增强模式（TUN）下可达；系统代理 `127.0.0.1:12450` 对 HTTPS 握手失败，pip 需按主机名绕过（`no_proxy=pypi.org,files.pythonhosted.org`）。脚本本身运行时拦截全部网络请求，载入必须是零网络。
- 环境两处实测注记（2026-12-18）：① MNE 的配置文件在权限闸门外（用户目录下的 `.mne\mne-python.json` 可读不可写），因此把 `_MNE_FAKE_HOME_DIR` 指向仓库外固定目录下的 `logs\mne-home`，并把原配置的两个键（`MNE_DATA`、`MOABB_DOWNLOAD_PROVIDER=upstream`）原样复制到该目录的 `.mne\mne-python.json`，使 MNE 行为与 2026-12-11 那次一致。② 本机 pip 的 HTTP 缓存约 663 MB，带缓存装包会空转（实测 218 s CPU、零网络连接），装依赖与 moabb 时一律加 `--no-cache-dir`。
- 容量：按 22 通道协议，15 人两 session 的 epoch 约 2.2 GB、单被试 raw 瞬时约 0.5 GB；脚本逐被试算完协方差即释放 epoch，不缓存 X。「按名称选 22 通道」是硬约束，不先选会到约 6.1 GB，且切空间维数从 253 变成 1953，与 2a 的数字不再可比。
- 耗时（2026-12-18 实测）：总 503.5 s（约 8.4 分钟），其中载入 15 人 55.2 s；其后是协方差、15 折 × 3 条件的主分析、15 折 × 3 条件的副分析与 15 人的预检 A（训练量 14×400 = 5600 条、切空间 253 维）。
- 措辞：只有实验设计能排除混杂时才写「说明 / 证明 / 表明」，否则写「观察到 / 未缩小 / 低于 / 高于」；限制句是刻意保留的，不为通顺删掉。
- 内部交接地图只在里程碑更新（过程文件，不随本快照发布）；`HANDOFF.md` 不改。实现落地后同步内部交付物清单的文件清单与公开副本的 MANIFEST（v1.4 才进公开副本），那是文件改动，另行决定。内部交接地图与内部交付物清单均为过程文件，不随本快照发布。

## 预设限制句（写报告时与本节同源）

- 训练量差 2.4 倍：2a 的 LOSO 训练量是 8×288 = 2304 条，Wang2025 主分析是 14×400 = 5600 条（副分析 14×240 = 3360 条）。两边的配对差不能当作同一条件下的重复。
- 其余不可比项沿用 `CROSS_DATASET_PROTOCOL.md`：采样率与点数 250 Hz / 1001 对 256 Hz / 1024；通道来源不同（2a 是设备原始 22 通道，Wang2025 是从 62 里按名称选，montage 为 `colin27_1005`）；依赖栈不同（moabb 1.7.2 对 1.8.0）；每天 run 结构不同。
- v2b 是「目标被试有无标签校准段」的适应性评估，v2 是用到目标 session 无标签协方差的直推式评估，两者都不代表零校准部署。v2b 低于 v2 不能单独证明 v2 的收益来自测试分布信息；v2b 高于基线也不能单独证明个体差异机制或普遍泛化收益。
- 越界预警：即使主检验在 Wang2025 上显著，也只能写「在 Wang2025 上观察到 v2b 高于未对齐基线，方向与 2a 一致」；2a 上这一条本身是单一数据集上的固定干预结果，不能写「复现 / 证明」。
- 外部验证不成立时，只写「在 Wang2025 上未观察到与 2a 同向的重居中收益」，并同步内部交付物清单的「未做但已声明」条目（过程文件，不随本快照发布）。
