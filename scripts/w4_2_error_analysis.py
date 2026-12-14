"""
W4-2  误差分析：为什么总是 feet 和 tongue？

三件事：
  1. 把"最难的一对"（feet vs tongue）单独拿出来做二分类，看是"被别的类挤压"
     还是"这两类本身就分不开"。
  2. 同一对被试的 LOSO（换人）也做一遍，看换人之后还剩多少。
  3. 画"同人跨 session" vs "LOSO 换人"的散点，看两者是否相关——
     也就是说，一个人自己练得好，是否意味着他更容易被别人的模型认出来。

运行：
  python w4_2_error_analysis.py
输出：
  results/w4_feet_tongue.csv
  figs/w4_error_analysis.png
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mne
from mne.decoding import CSP
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

mne.set_log_level("ERROR")

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
RES = ROOT / "results"
FIG = ROOT / "figs"

np.random.seed(SEED)

SUBJECTS = list(range(1, 10))
PAIR = ("feet", "tongue")


def make_csp(n_comp=4):
    return Pipeline([
        ("csp", CSP(n_components=n_comp, reg="ledoit_wolf", log=True, norm_trace=False)),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


def subset(X, y, keep):
    m = np.isin(y, keep)
    return X[m], y[m]


# ------------------------------------------------------------------ 载入
print("=" * 70)
print("载入 9 个被试")
print("=" * 70)
ds = BNCI2014_001()
ds.download(path=str(DATA_DIR), accept=True, verbose=False)
paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)

data = {}
for s in SUBJECTS:
    X, y, meta = paradigm.get_data(dataset=ds, subjects=[s])
    data[s] = {}
    for sess in ("0train", "1test"):
        m = (meta["session"] == sess).to_numpy()
        data[s][sess] = (X[m], y[m])
    print(f"  被试 {s} ok", flush=True)

# ------------------------------------------- 1. 同人：feet vs tongue 二分类
print()
print("=" * 70)
print("1. 同一个人：只分 feet / tongue（跨 session）")
print("=" * 70)

rows = []
for s in SUBJECTS:
    X_tr, y_tr = subset(*data[s]["0train"], PAIR)
    X_te, y_te = subset(*data[s]["1test"], PAIR)
    acc = float((make_csp().fit(X_tr, y_tr).predict(X_te) == y_te).mean())
    rows.append(dict(subject=s, ft_within=acc))
    print(f"  被试 {s}: {acc:.3f}", flush=True)

df = pd.DataFrame(rows)
print(f"\n均值：{df.ft_within.mean():.4f} ± {df.ft_within.std():.4f}（随机 0.50）")
print("对照：四分类时 feet 只有 65% 被认对、tongue 72%（W2），一半错误流向对方。")

# --------------------------------------------- 2. LOSO：同样的二分类
print()
print("=" * 70)
print("2. 换人：8 个人的 feet/tongue 训练 → 第 9 个人的 feet/tongue")
print("=" * 70)

X_all, y_all, sid = [], [], []
for s in SUBJECTS:
    X_tr, y_tr = subset(*data[s]["0train"], PAIR)
    X_all.append(X_tr)
    y_all.append(y_tr)
    sid.append(np.full(len(y_tr), s))
X_all = np.concatenate(X_all)
y_all = np.concatenate(y_all)
sid = np.concatenate(sid)

for s in SUBJECTS:
    tr = sid != s
    X_te, y_te = subset(*data[s]["1test"], PAIR)
    acc = float((make_csp().fit(X_all[tr], y_all[tr]).predict(X_te) == y_te).mean())
    df.loc[df.subject == s, "ft_loso"] = acc
    print(f"  被试 {s}: {acc:.3f}", flush=True)

print(f"\n均值：{df.ft_loso.mean():.4f} ± {df.ft_loso.std():.4f}（随机 0.50）")
df.to_csv(RES / "w4_feet_tongue.csv", index=False)

# --------------------------------------------------- 3. 两种能力的相关
w3 = pd.read_csv(RES / "w3_three_methods.csv")
w4 = pd.read_csv(RES / "w4_loso.csv")
merged = w3[["subject", "csp_cross"]].merge(w4[["subject", "csp_loso_cs"]], on="subject")

r_p, p_p = pearsonr(merged.csp_cross, merged.csp_loso_cs)
r_s, p_s = spearmanr(merged.csp_cross, merged.csp_loso_cs)
print()
print("=" * 70)
print("3. 「同人跨 session」和「换人」两种成绩是否相关")
print("=" * 70)
print(f"  四分类：Pearson r = {r_p:.3f} (p={p_p:.3f})   Spearman rho = {r_s:.3f} (p={p_s:.3f})")
r_p2, p_p2 = pearsonr(df.ft_within, df.ft_loso)
print(f"  feet/tongue 二分类：Pearson r = {r_p2:.3f} (p={p_p2:.3f})")

# ------------------------------------------------------------------ 作图
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

ax = axes[0]
xs = np.arange(len(df))
ax.bar(xs - 0.2, df.ft_within, 0.4, label="within-subject", color="#4c72b0")
ax.bar(xs + 0.2, df.ft_loso, 0.4, label="leave-one-subject-out", color="#dd8452")
ax.axhline(0.5, color="#888888", ls=":", lw=1.2)
ax.text(0.02, 0.515, "chance 0.50", transform=ax.get_yaxis_transform(), fontsize=8, color="#666")
ax.set_xticks(xs)
ax.set_xticklabels([f"S{s}" for s in df.subject])
ax.set_ylim(0, 1)
ax.set_ylabel("accuracy (feet vs tongue)")
ax.set_title("Hardest pair only: feet vs tongue")
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
ax.scatter(merged.csp_cross, merged.csp_loso_cs, s=45, color="#4c72b0")
for _, r in merged.iterrows():
    ax.annotate(f"S{int(r.subject)}", (r.csp_cross, r.csp_loso_cs),
                textcoords="offset points", xytext=(4, 4), fontsize=7.5)
lim = [0.15, 0.85]
ax.plot(lim, lim, ls="--", color="#aaaaaa", lw=1)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("within-subject cross-session (4 classes)")
ax.set_ylabel("leave-one-subject-out (4 classes)")
ax.set_title(f"Who you are vs who trains you\nr = {r_p:.2f} (p = {p_p:.2f})")
ax.grid(alpha=0.3)

ax = axes[2]
ax.scatter(df.ft_within, df.ft_loso, s=45, color="#dd8452")
for _, r in df.iterrows():
    ax.annotate(f"S{int(r.subject)}", (r.ft_within, r.ft_loso),
                textcoords="offset points", xytext=(4, 4), fontsize=7.5)
lim2 = [0.2, 1.0]
ax.plot(lim2, lim2, ls="--", color="#aaaaaa", lw=1)
ax.set_xlim(lim2)
ax.set_ylim(lim2)
ax.set_xlabel("within-subject (feet vs tongue)")
ax.set_ylabel("leave-one-subject-out (feet vs tongue)")
ax.set_title(f"Same question, same pair\nr = {r_p2:.2f} (p = {p_p2:.2f})")
ax.grid(alpha=0.3)

fig.tight_layout()
out = FIG / "w4_error_analysis.png"
fig.savefig(out, dpi=150)
print()
print(f"图已保存：{out}")
