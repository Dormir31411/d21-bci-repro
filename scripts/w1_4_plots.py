"""W1-4：画 ERP（时域平均）和 PSD（频域功率谱），被试 1。

两个问题：
  时域 —— 锁时平均之后，四类运动想象的波形有没有差别？（基本没有明显差别，
           这是正常的，运动想象不是诱发电位）
  频域 —— 8–13 Hz（mu）和 13–30 Hz（beta）的功率，在左右手之间是否在 C3 / C4
           上表现相反？（有，这就是 CSP 能work 的原因）

输出：
  figs/w1_erp.png
  figs/w1_psd.png
  stdout 里的数字表格（报告要引用这些数，不要只贴图）

运行：
    python w1_4_plots.py
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")            # 不弹窗，直接存文件
import matplotlib.pyplot as plt
from scipy.signal import welch

import moabb
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

# --------------------------------------------------------------------------
# 0. 路径与环境
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
FIG_DIR = ROOT / "figs"
FIG_DIR.mkdir(exist_ok=True)

moabb.set_download_dir(str(DATA_DIR))
moabb.set_download_provider("upstream")

SFREQ = 250.0
T_MIN, T_MAX = 0.0, 4.0          # cue 后 2–6 s 的 4 秒
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]
COLORS = {
    "left_hand": "#1f77b4",
    "right_hand": "#d62728",
    "feet": "#2ca02c",
    "tongue": "#9467bd",
}

ds = BNCI2014_001()

# 用 1–40 Hz 的宽一点的带通：8–32 Hz 的默认设置会把 mu 峰削掉一半，
# 也会把 30 Hz 以上全滤掉，画 PSD 时看不出 beta 的上沿。
# ERP 用 4–30 Hz：1 Hz 高通在这个只有 4 秒的窗里，会在 epoch 起点留一个
# 十几 µV 的低频摆动（滤波器的边缘效应），看图的人会把它当成"诱发电位"。
paradigm_erp = MotorImagery(fmin=4.0, fmax=30.0)
X_erp, y_erp, _ = paradigm_erp.get_data(dataset=ds, subjects=[1])

# PSD 用 1–40 Hz：要看 8–13 Hz 的 mu 峰和 13–30 Hz 的 beta，带宽太窄会削掉峰顶；
# 下限取 1 而不是 0，是为了去掉直流的慢漂移。
paradigm_psd = MotorImagery(fmin=1.0, fmax=40.0)
X, y, meta = paradigm_psd.get_data(dataset=ds, subjects=[1])

print(f"ERP 数据 X_erp 形状 {X_erp.shape}  (试次, 通道, 时间点)")
print(f"PSD 数据 X     形状 {X.shape}")
print(f"时间轴 {T_MIN}–{T_MAX} s, 采样率 {SFREQ:.0f} Hz")

n_times = X_erp.shape[2]
t = np.linspace(T_MIN, T_MAX, n_times)

ch_names = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
]
idx = {name: i for i, name in enumerate(ch_names)}

# --------------------------------------------------------------------------
# 1. ERP：按类别平均波形
# --------------------------------------------------------------------------
ERP_CHANNELS = ["C3", "Cz", "C4", "CPz"]

fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
for ax, ch in zip(axes.ravel(), ERP_CHANNELS):
    for cls in CLASSES:
        m = (y_erp == cls)
        avg = X_erp[m, idx[ch], :].mean(axis=0)
        ax.plot(t, avg, color=COLORS[cls], lw=1.3,
                label=f"{cls} (n={m.sum()})")
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.axvline(0, color="grey", lw=0.6, ls=":")
    ax.set_title(ch)
    ax.set_ylabel("amplitude (µV)")
    ax.grid(alpha=0.25)

for ax in axes[-1]:
    ax.set_xlabel("time from cue (s)")
axes[0, 0].legend(fontsize=8, loc="upper right")
fig.suptitle("W1-4  Cue-locked averages, subject 1, both sessions "
             "(band-pass 4–30 Hz)", fontsize=11)
fig.tight_layout()
erp_path = FIG_DIR / "w1_erp.png"
fig.savefig(erp_path, dpi=150)
plt.close(fig)

# --------------------------------------------------------------------------
# 2. PSD：每个试次算 Welch，再按类别平均
# --------------------------------------------------------------------------
NPERSEG = 256                    # 256/250 ≈ 1.02 s 的窗，频率分辨率 ≈ 1 Hz
freqs, psd_cache = None, None

# psd[trial, channel, freq]
psd = np.empty((X.shape[0], X.shape[1], 0))
for i in range(X.shape[0]):
    f, p = welch(X[i], fs=SFREQ, nperseg=NPERSEG, axis=-1)
    if psd.shape[2] != p.shape[1]:
        psd = np.empty((X.shape[0], X.shape[1], p.shape[1]))
        freqs = f
    psd[i] = p

band_mu = (freqs >= 8) & (freqs <= 13)
band_beta = (freqs >= 13) & (freqs <= 30)
plot_mask = (freqs >= 1) & (freqs <= 40)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
for ax, ch in zip(axes, ["C3", "C4"]):
    for cls in CLASSES:
        m = (y == cls)
        spec = psd[m, idx[ch], :][:, plot_mask].mean(axis=0)
        ax.semilogy(freqs[plot_mask], spec, color=COLORS[cls], lw=1.3, label=cls)
    # 标出每条曲线 mu 峰的峰频（8–13 Hz 内功率最大的频点）
    for cls in CLASSES:
        m = (y == cls)
        seg = psd[m, idx[ch], :][:, band_mu].mean(axis=0)
        fpk = freqs[band_mu][np.argmax(seg)]
        print(f"  {ch} {cls:12s} mu 峰频 ≈ {fpk:5.1f} Hz")
    ax.axvspan(8, 13, color="orange", alpha=0.12)
    ax.axvspan(13, 30, color="steelblue", alpha=0.10)
    ax.set_title(f"{ch}  (mu 8–13 Hz shaded orange, beta 13–30 Hz blue)")
    ax.set_xlabel("frequency (Hz)")
    ax.grid(alpha=0.25, which="both")
    ax.set_xlim(1, 40)
axes[0].set_ylabel("power (µV²/Hz, log)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
           fontsize=9, bbox_to_anchor=(0.5, 0.005))
fig.suptitle("W1-4  Welch PSD per condition, subject 1 "
             f"(nperseg={NPERSEG}, {SFREQ:.0f} Hz)", fontsize=11)
fig.tight_layout(rect=(0, 0.09, 1, 1))
psd_path = FIG_DIR / "w1_psd.png"
fig.savefig(psd_path, dpi=150)
plt.close(fig)

# --------------------------------------------------------------------------
# 3. 打印数字：mu / beta 频带功率表
# --------------------------------------------------------------------------
print("\n每类试次数：")
for cls in CLASSES:
    print(f"  {cls:12s} {(y == cls).sum()}")

print("\n8–13 Hz (mu) 平均功率，单位 µV²/Hz：")
print(f"{'channel':>8s}" + "".join(f"{c:>12s}" for c in CLASSES))
for ch in ["C3", "Cz", "C4", "CPz"]:
    row = [psd[y == cls, idx[ch], :][:, band_mu].mean() for cls in CLASSES]
    print(f"{ch:>8s}" + "".join(f"{v:12.2f}" for v in row))

print("\n13–30 Hz (beta) 平均功率，单位 µV²/Hz：")
print(f"{'channel':>8s}" + "".join(f"{c:>12s}" for c in CLASSES))
for ch in ["C3", "Cz", "C4", "CPz"]:
    row = [psd[y == cls, idx[ch], :][:, band_beta].mean() for cls in CLASSES]
    print(f"{ch:>8s}" + "".join(f"{v:12.2f}" for v in row))

# 左右手的 mu 功率比：C3 与 C4 的比值应当朝相反方向
mu_c3 = {cls: psd[y == cls, idx["C3"], :][:, band_mu].mean() for cls in CLASSES}
mu_c4 = {cls: psd[y == cls, idx["C4"], :][:, band_mu].mean() for cls in CLASSES}
print("\n左右 C3/C4 的 mu 功率比（看左右手是否反向）：")
for cls in CLASSES:
    print(f"  {cls:12s} C3/C4 = {mu_c3[cls] / mu_c4[cls]:.3f}")

print(f"\n图已保存：\n  {erp_path}\n  {psd_path}")
print("\nW1-4 完成：时域几乎看不出类别差异，频域能看出 —— 这个反差本身就是答案。")
