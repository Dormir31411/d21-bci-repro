# 跨数据集核验实验约定：在 Wang2025 上看三方法排序是否同向

状态：首次运行前固定（2026-12-11）  
基线：`65d6ae7`（分支 `v2-recentering`）；前置为 `CROSS_DATASET_FEASIBILITY.md` 第三版（E 节冒烟已通过，限定 sub-01）
修订记录：2026-12-11（15 人全量跑完后）只改「运行约束」里的「耗时」各条并补两条实现注记；分析参数、断言、输出文件与检验口径未改。

## 问题

在 Wang2025（ZJU-MI-EEG / MI4）上，用与 v1 相同的预处理和三个方法（CSP+LDA、MDM、切空间+LR），在同一人跨天（session `"0"` → session `"1"`）评估下，三方法的相对高低是否与 2a 上观察到的排序方向一致？

解释边界：本实验只报告排序方向的关联。2a 上主对比（切空间 vs CSP）本身未达显著（内部逐周记录记 p ≈ 0.18，且那是配对符号检验口径；该记录为过程文件，不随本快照发布），因此无论 Wang2025 上结果如何，都不写成「复现」「证明」或「说明」，只写「观察到……方向一致 / 未复现」。不与 2a 的绝对值比较。

## 固定设计

- 被试：Wang2025 的 15 名被试（1–15），全部保留，不剔除异常被试。
- 数据：`MI4/sub-NN`，每天两个 run（`0calibration` 240 trial + `1feedback` 160 trial），两天映射为 session `"0"` / `"1"`；session 键是字符串 `"0"` / `"1"`，被试键是 int。
- 通道：按名称从 62 通道里选 2a 的 22 个电极。顺序以 2a 实际产出的 `info['ch_names']` 为准（见「预设产物」的 `config/channel_order_2a.json`），以 `channels=<list>` 传入 paradigm；每个被试都断言 `X.info['ch_names']` 与该文件逐项相等，不等即停止。必须传 list，不能传 set。
- 采样率与点数：256 Hz；窗口按 dataset interval 切（paradigm 的 `tmax=None`），断言 `X.shape[2] == 1024`。禁止 `tmax=4.0`：会切到 1025 点（末采样是下一个 trial 的第 1 点），并使每个 run 的最后一个 trial 因越界被丢掉。
- 预处理：8–30 Hz 带通（按 Hz 定义，与 v1 一致）；协方差 `Covariances(estimator="lwf")`；随机种子 42。
- 模型：CSP+LDA = `CSP(n_components=k, reg="ledoit_wolf", log=True, norm_trace=False)` + `LDA(solver="lsqr", shrinkage="auto")`；MDM = `MDM(metric="riemann")`；切空间+LR = `TangentSpace(metric="riemann")` + `LogisticRegression(max_iter=2000, random_state=42)`。
- CSP 成分数 k：与 v1 `w3_3` 同口径。在训练段（session `"0"`）内部用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`、`scoring="accuracy"`、`n_jobs=1` 对候选 `{2, 4, 6, 8}` 做交叉验证，取平均准确率最高者；并列取较小的 k（v1 用 `max(cv_scores, key=...)`，dict 插入顺序是 2,4,6,8，并列时返回先出现的键）。逐被试记录进结果表。测试段（session `"1"`）不参与选 k，测试集只预测一次。选定 k 后，用整个训练段（session `"0"` 的全部 400 条）重新拟合 CSP+LDA，再在 session `"1"` 上预测一次；不得使用交叉验证折内拟合的模型做预测。
- 主比较（主分析）：同一人跨天，session `"0"` 的 400 trial（cal 240 + fb 160）训练，session `"1"` 的 400 trial 测试；三个方法各出一个逐被试准确率。
- 主对比（预注册）：只对「切空间 vs CSP」这一对做检验，与 v1 同一对方法；CSP vs MDM、切空间 vs MDM 两对只报描述性，不做检验。
- 主检验：对 15 名被试的逐被试配对差做双侧符号翻转置换检验，穷举全部 `2^15 = 32768` 种符号组合；检验单位是被试，不把 trial 当独立样本。v1 W3 的 p ≈ 0.18 是配对符号检验（二项，7/9 → 0.1797），与本协议的符号翻转置换不是同一个检验，两者不可并排比较。
- 次要比较（副分析）：两侧都只取 cal（session `"0"` cal 240 → session `"1"` cal 240），用于检验 fb 段是否带来额外成分。训练集变了，副分析各自重新选 k，不沿用主分析的 k。只报均值、标准差与逐被试数，不做显著性检验。
- 排序对照：与 2a 的 `results/w3_three_methods.csv` 三方法跨 session 排序（CSP 0.5949 / MDM 0.5737 / 切空间 0.6701）比方向，不比绝对值；对标的是这张表，不是 `results/w4_loso.csv`（后者是换人口径，且只有两个方法）。
- 不做：B（2a 训练的模型迁移到 Wang2025）暂不做，写进「未做但已声明」；不做左右手二分类（`w3_three_methods.csv` 无此列）；不根据结果追加模型、参考点变体或重复次数。

## 基线核验与输出

- 摆放核验：每个被试的 4 个文件按 URL 派生布局（`<MNE_DATASETS_WANG2025_PATH>/MNE-wang2025-data/datasets/Jiaheng-Wang/ZJU-MI-EEG/resolve/main/MI4/sub-NN/*.mat`，不含主机名）硬链接到位后，跑 `Wang2025().get_data(subjects=[n])`，断言零网络请求（拦截 `requests.adapters.HTTPAdapter.send` 与 `urllib.request.urlopen`）、返回 2 个 session、4 个 run 的形状为 `(62, 1280, 240)` / `(62, 1280, 160)`、事件数 240 / 160 / 240 / 160、每类 60 / 40。
- 通道核验：每个被试断言 `X.info['ch_names']` 与 `config/channel_order_2a.json` 逐项相等，且 `X.shape[1] == 22`。
- 点数核验：断言 `X.shape[2] == 1024`。
- 通道类型核验：任何绕过 paradigm 直接用 raw 的路径（自建 epoching、`return_raws=True`、`raw.get_data()`、直接对 raw 算协方差）必须先 `pick_types(eeg=True)` 并断言通道数；走 paradigm 的路径由 MNE 默认排除 stim，仍需断言 `X.shape[1] == 22`。
- 失败即停：以上任一断言不通过时，立即停止并报出被试号、断言名、期望值与实际值；不跳过该被试继续跑，不临时替换被试或放宽断言，也不写出 `results/xds_*` 结论文件（已写出的半成品要删除）。这与「被试全部保留，不剔除异常被试」一致：断言失败是停止条件，不是剔除理由。
- 主结果：15 名被试 × 三个方法的逐被试 `*_cross` 准确率、组均值与标准差。同口径的 session `"1"` 内 5 折 CV 参考值与 gap 一并输出（与 `w3_three_methods.csv` 的列结构一致），只作描述性，不做检验。
- 主检验输出：切空间 − CSP 的逐被试差、组均值、双侧符号翻转置换 p（穷举 32768）。
- 副分析输出：cal-only 条件下的 `*_cross`，只作描述性。
- B3 ③ 的关闭条件：15 个被试的 `get_data` 全部成功、每个被试返回 2 个 session、4 个 run 的形状均为 `(62, 1280, 240)` / `(62, 1280, 160)`，并把 15 个被试的 session 数、形状、事件数写进 `results/xds_dataset_check.csv` 作为证据。只跑通 sub-01 不能关；跑 15 个但任一 session 缺失也不能关。

## 预设产物

- `config/channel_order_2a.json`：2a 实际通道顺序契约，由 `scripts/` 下的只读脚本生成，文件内记 dataset code、moabb / mne 版本与生成日期；后续脚本读它，不再依赖「跑一遍才知道」。
- `scripts/xds_channel_order.py`：生成 `config/channel_order_2a.json` 的只读脚本，在 `bci` 环境跑一次，不安装、不升级、不下载（脚本内拦截全部 HTTP 请求）。
- `scripts/xds_place_subject.py`：参数化摆放，只传被试号。按 moabb 自己的 `dl._normalize_destination` + `dl._sanitize_path` 计算目标路径：import 后断言这两个函数存在，并用 sub-01 的 URL 断言算出的相对路径等于实测值 `datasets/Jiaheng-Wang/ZJU-MI-EEG/resolve/main/MI4/sub-01/s1_calibration.mat`；任一不符即报错退出，不静默 fallback 到自己拼路径。幂等（已存在且大小一致则跳过，不一致报错不覆盖）；跨卷时 `os.link` 失败回退 `shutil.copy2` 并提示占双倍盘；带 `--verify`。
- `scripts/xds_select_k.py`：选 k 步（w2 等价）。
- `scripts/xds_cross_day.py`：跨天评估步（w3 等价）。
- `results/xds_select_k_subject.csv`
- `results/xds_cross_day_subject.csv`
- `results/xds_cross_day_summary.md`（必须记录环境指纹：`moabb` 版本与源码 commit、`mne` 版本、Python 版本、`config/channel_order_2a.json` 的 sha256、本次实际读入的数据文件总字节数）
- `results/xds_cal_only_subject.csv`（副分析）
- `results/xds_dataset_check.csv`（B3 ③ 的证据）

## 运行约束

- 环境：独立 venv（不加 `--system-site-packages`），`moabb 1.8.0`（commit `555d14a` 的源码包本地安装）、`mne 1.13.2`；不动 `bci` 环境，不升级 `bci` 里的 moabb。
- 数据与镜像都落在仓库外（`%TEMP%\xds-smoke\data` 与 `MNE_DATASETS_WANG2025_PATH`）；原始数据不进 git。
- 网络前提（本机当前状态）：必须开 SakuraCat 的增强模式（TUN）才通；系统代理 `127.0.0.1:12450` 对 HTTPS 全部握手失败；这份仓库的 LFS 走 `us.aws.cdn.hf.co`（Xet bridge），不是 `cdn-lfs.huggingface.co`。
- 容量：按 22 通道协议，15 个被试的 epoch 数组约 2.2 GB，单被试 raw 瞬时约 0.5 GB。不先按名称选 22 通道会到约 6.1 GB、切空间维数从 253 变成 1953，且与 2a 的数字不再可比——「按名称选 22 通道」是硬约束，不是优化项。
- 耗时（15 人实测，2026-12-11，替换此前估算）：三行分开记，不把「含下载的合计」与「下载本身」合成一个数；下载时间随网络波动。
- 耗时 · 载入+计算：选 k 步 15 人合计 469.1 s（载入 68.3 s + 主分析选 k 计算 239.0 s + 副分析选 k 计算 161.8 s，约 31.3 s/人）；跨天评估步 15 人合计 199.7 s（载入 68.4 s + 主分析 114.5 s + 副分析 16.8 s，约 13.3 s/人）。两步合计 668.8 s ≈ 11.1 min；两步连跑的墙钟为 19:48:58 → 20:00:18（11 min 20 s，差额是解释器启动、import 与写文件）。两步各自载入一次数据，载入时间因此被计两次。
- 耗时 · 下载：14 名被试真实下载合计 659.7 s ≈ 11.0 min（44.7–58.3 s/人，均值 47.1 s，每被试 253,956,256 字节）；sub-01 当时已在盘上（0.9 s，未走网络）。这组数字来自仓库外的运行日志（`%TEMP%\xds-smoke\full-run\dl_sub-NN.log`），不在 `results/*.csv` 里。
- 耗时 · 合计：按实测分量相加约 22.5 min（下载 11.0 min + 摆放与 `get_data` 校验 0.3 min + 载入与计算 11.1 min），不是一次连续墙钟（中间有人工停顿）。摆放是硬链接（15 人 `place_seconds` 合计 0.0 s）；`--verify` 的 `get_data` 载入 15 人合计 19.2 s（0.9–2.3 s/人）。
- 耗时 · 与原估算和 v1 基线比：实测载入+计算 11.1 min 高于本节原估算的 8–10 min；副分析计算实测 178.6 s ≈ 3.0 min（选 k 161.8 s + 评估 16.8 s），低于原估算的约 6 min。同口径纯计算对比：选 k 主分析 15.9 s/人对 `w2_2` 被试 1 的 16.5 s/人，跨天主分析 7.6 s/人对 `w3_3` 九人平均 6.06 s/人（训练量不同，2a 288 vs Wang2025 400 trial，只作量级参考）。注意 `results/w2_csp_all_subjects.csv` 的 9 人平均 55.2 s 含下载时间，不可作基线；`HANDOFF.md` 写的「每个 17 s」是被试 1 的值。`runtime_s` 一律不含下载，下载单独计时。
- sub-01 端到端实测按本协议的主分析口径跑（选 k → 用整个训练段重训 → 跨天评估 → 三方法 + session `"1"` 内 CV 参考值），并把下载、载入、计算分开计时；实测结果用于替换本节的耗时估算。（已执行：sub-01 与 15 人全量均按此口径跑，实测值见上面「耗时」各条。）
- 实现注记一（镜像根目录）：`MNE_DATASETS_WANG2025_PATH` 指向的镜像根目录必须预先存在。mne 的 `_get_path` 在配置目录不存在时抛 `FileNotFoundError`，报文写「MNE_DATA」，与真实原因（Wang2025 的目录未建）不对应，容易误判成数据源问题；`scripts/xds_place_subject.py` 因此自建镜像根目录，不依赖 mne 隐式创建。
- 实现注记二（证据表）：`scripts/xds_place_subject.py` 的 `--check-csv` 把该被试的 `--verify` 结果写成 `xds_dataset_check.csv` 的一行（同名被试覆盖、按被试号排序），字段含 session 键、run 数、`.mat` 形状、每 run 事件数、每类 trial 数、字节数、载入秒数、网络请求次数与 moabb / mne / Python 版本；不传 `--check-csv` 时只做断言、不写证据表。15 人全过后即 `results/xds_dataset_check.csv`（B3 ③ 的证据）。
- 不覆盖任何 v1 CSV 或图、不手改 `results/*.csv`、不改 `v1.0` 标签。
- 措辞：只有实验设计能排除混杂时才写「说明 / 证明 / 表明」，否则写「观察到 / 未缩小 / 低于 / 高于」；限制句是刻意保留的，不为通顺删掉。
- 内部交接地图只在里程碑更新；`HANDOFF.md` 那句耗时本协议只在上面注明，不改 v1 文档。实现落地后同步内部交付物清单的文件清单（新增 `config/`、`scripts/xds_*.py`、`results/xds_*`），那是文件改动，另行决定。内部交接地图与内部交付物清单均为过程文件，不随本快照发布。

## 预设限制句（写报告时与本节同源）

- 绝对值不可比的五条：训练量 288（2a 每 session）vs 400（Wang2025 每 session）；每天 run 结构不同（2a 每天 6 runs，Wang2025 每天 cal 240 + fb 160 混合）；采样率与点数 250 Hz / 1001 vs 256 Hz / 1024；通道来源不同（2a 是设备原始 22 通道，Wang2025 是从 62 里按名称选，电极位置来自 `colin27_1005` 标准 montage）；依赖栈不同（moabb 1.7.2 vs 1.8.0）。
- 越界预警：即使主对比在 Wang2025 上显著，也只能写「在 Wang2025 上观察到切空间高于 CSP，方向与 2a 一致」；2a 上这一对本身 p ≈ 0.18 未达显著，不能写「复现 / 证明」。
- fb 段：加载器注释写 fb 在线最长 10 s，但发布把每个 trial 存成 −1 到 4 s（已核，实测 1280 点）；fb 段是否含反馈呈现带来的额外成分未核，cal→fb 的差值不能全部归因于「在线段更难」。副分析（两侧 cal-only）用于检验这一点。
- gap 的额外混杂：Wang2025 的 session 内 CV 参考值与 gap 额外包含 cal+fb 混合与训练量差异，只能作描述性。
- 外部验证不成立时，只写「在 Wang2025 上未复现 2a 的排序」，并同步内部交付物清单的「未做但已声明」条目（过程文件，不随本快照发布）。
