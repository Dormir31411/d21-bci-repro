"""W1-3：看懂 BNCI2014_001 的数据结构（被试 1）。

三层结构，从上到下：
    数据集 -> session（train / test）-> run（原始连续记录 Raw）
再往下才是建模用的张量 X：(trial, channel, time)。

运行：
    python w1_3_structure.py
"""

from pathlib import Path

import numpy as np
import moabb
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
moabb.set_download_dir(str(DATA_DIR))
moabb.set_download_provider("upstream")

ds = BNCI2014_001()

# ==========================================================================
# 1. 原始数据层：session -> run -> mne.io.Raw
# ==========================================================================
print("=" * 70)
print("1. 原始数据（Raw）层")
print("=" * 70)

data = ds.get_data(subjects=[1])          # {subject: {session: {run: Raw}}}
print("data 的键（被试）:", list(data.keys()))
sessions = data[1]
print("session 的键      :", list(sessions.keys()))

for sess_name, runs in sessions.items():
    print(f"\n--- session '{sess_name}'：{len(runs)} 个 run ---")
    for run_name, raw in runs.items():
        print(f"  run {run_name}: {raw.n_times} 点 / "
              f"{raw.n_times / raw.info['sfreq']:.0f} 秒, "
              f"{len(raw.ch_names)} 通道, "
              f"{len(raw.annotations)} 个标注")

# 拿第一个 run 看细节
first_raw = sessions["0train"]["0"]
print("\n第一个 run 的通道名（22 EEG + 3 EOG + 1 个 STI 触发通道）：")
print(first_raw.ch_names)
print("采样率 sfreq :", first_raw.info["sfreq"], "Hz")
print("通道类型     :", first_raw.get_channel_types())
print("\n前 5 个标注（description / onset / duration）：")
for ann in list(first_raw.annotations)[:5]:
    print(f"  {ann['description']:12s} onset={ann['onset']:8.2f}s "
          f"duration={ann['duration']:.2f}s")

# ==========================================================================
# 2. 建模层：paradigm 把 Raw 切成 epoch，得到 X / y
# ==========================================================================
print()
print("=" * 70)
print("2. 建模层：X（试次, 通道, 时间点）与 y（标签）")
print("=" * 70)

paradigm = MotorImagery()     # 默认 fmin=8, fmax=32 Hz
print("paradigm 滤波范围 :", paradigm.filters.__class__.__name__)

X, y, meta = paradigm.get_data(dataset=ds, subjects=[1])

print("\nX 的形状 :", X.shape, " -> (试次, 通道, 时间点)")
print("X 的数据类型 :", X.dtype)
print("y 的形状 :", y.shape)

# 2a 的 cue 后时间窗是 2–6 s，共 4 秒；250 Hz 下 4 秒 = 1000 个间隔
print(f"\n时间点数 {X.shape[2]}：4 秒 × 250 Hz = 1000 个间隔，"
      f"含首尾两端共 {int(4 * 250) + 1} 个采样点")

labels, counts = np.unique(y, return_counts=True)
print("\n标签分布：")
for lab, cnt in zip(labels, counts):
    print(f"  {lab:12s} {cnt:4d} 个试次")

print("\nmeta 的列 :", list(meta.columns))
print("meta 前 3 行：")
print(meta.head(3).to_string())

# 每个 session 各贡献多少试次
if "session" in meta.columns:
    print("\n按 session 分组的试次数：")
    print(meta["session"].value_counts().to_string())

print("\n单个试次的数值范围 : "
      f"min={X.min():.2f}, max={X.max():.2f}, mean={X.mean():.3f}")
print("\nW1-3 完成：你已经看到 X 是三维的，第三维是时间点而不是频率。")
