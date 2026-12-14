"""
W3-3  三种方法 × 9 个被试：谁更抗 session 差异？

一个 script 里跑完三个基线，保证：
  · 同一份预处理（8–30 Hz、0–4 s、22 个 EEG 通道）
  · 同一个划分（0train → 1test）
  · 同一个 gap 定义（1test 内部 5 折 CV − 跨 session）
  · CSP 的成分数沿用 W2 用训练集内 CV 选出来的那个值（不重新选，否则就不是同一条流水线）

输出：
  results/w3_three_methods.csv        每个被试 × 每个方法
  figs/w3_methods_compare.png         左侧逐被试柱状，右侧 gap 对比

运行：
  python w3_3_all_subjects.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mne
from mne.decoding import CSP
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

mne.set_log_level("ERROR")

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
RES = ROOT / "results"
FIG = ROOT / "figs"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

np.random.seed(SEED)

SUBJECTS = list(range(1, 10))
CLASSES = ["feet", "left_hand", "right_hand", "tongue"]


def make_csp(n_comp):
    return Pipeline([
        ("csp", CSP(n_components=n_comp, reg="ledoit_wolf", log=True,
                    norm_trace=False)),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


def make_ts():
    return Pipeline([
        ("ts", TangentSpace(metric="riemann")),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def cv_score(make_model, C, y, n_splits=5):
    """在给定数据内部做 5 折，返回各轮准确率均值。"""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    scores = []
    for tr, te in skf.split(C, y):
        m = make_model().fit(C[tr], y[tr])
        scores.append(float((m.predict(C[te]) == y[te]).mean()))
    return float(np.mean(scores))


# --------------------------------------------------------------- 读 W2 的成分数
w2 = pd.read_csv(RES / "w2_csp_all_subjects.csv")
n_comp_by_subject = dict(zip(w2["subject"], w2["n_components"]))

ds = BNCI2014_001()
ds.download(path=str(DATA_DIR), accept=True, verbose=False)
paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)

rows = []
for s in SUBJECTS:
    t0 = time.time()
    X, y, meta = paradigm.get_data(dataset=ds, subjects=[s])
    is_tr = (meta["session"] == "0train").to_numpy()
    is_te = (meta["session"] == "1test").to_numpy()
    X_tr, y_tr = X[is_tr], y[is_tr]
    X_te, y_te = X[is_te], y[is_te]

    cov = Covariances(estimator="lwf")
    C_tr = cov.fit_transform(X_tr)
    C_te = cov.transform(X_te)

    # --- 方法 1：CSP+LDA
    n_comp = int(n_comp_by_subject[s])
    csp_cross = float((make_csp(n_comp).fit(X_tr, y_tr).predict(X_te) == y_te).mean())
    csp_cv = cv_score(lambda: make_csp(n_comp), X_te, y_te)

    # --- 方法 2：MDM
    mdm_cross = float((MDM(metric="riemann").fit(C_tr, y_tr).predict(C_te) == y_te).mean())
    mdm_cv = cv_score(lambda: MDM(metric="riemann"), C_te, y_te)

    # --- 方法 3：切空间 + LR
    ts_cross = float((make_ts().fit(C_tr, y_tr).predict(C_te) == y_te).mean())
    ts_cv = cv_score(make_ts, C_te, y_te)

    rows.append(dict(subject=s, n_comp=n_comp,
                     csp_cross=csp_cross, csp_cv=csp_cv, csp_gap=csp_cv - csp_cross,
                     mdm_cross=mdm_cross, mdm_cv=mdm_cv, mdm_gap=mdm_cv - mdm_cross,
                     ts_cross=ts_cross, ts_cv=ts_cv, ts_gap=ts_cv - ts_cross,
                     runtime_s=round(time.time() - t0, 1)))
    r = rows[-1]
    print(f"被试 {s}: CSP {r['csp_cross']:.3f}/{r['csp_cv']:.3f}  "
          f"MDM {r['mdm_cross']:.3f}/{r['mdm_cv']:.3f}  "
          f"TS {r['ts_cross']:.3f}/{r['ts_cv']:.3f}  "
          f"({r['runtime_s']:.0f}s)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(RES / "w3_three_methods.csv", index=False)

# ------------------------------------------------------------------- 汇总
print()
print("=" * 74)
print("汇总（9 被试，均值 ± 标准差）")
print("=" * 74)
print(f"{'方法':<12}{'跨 session':>16}{'同协议上限':>16}{'gap':>16}")
summary = {}
for name, key in [("CSP+LDA", "csp"), ("MDM", "mdm"), ("切空间+LR", "ts")]:
    cross, cv, gap = df[f"{key}_cross"], df[f"{key}_cv"], df[f"{key}_gap"]
    summary[name] = (cross.mean(), cross.std(), cv.mean(), cv.std(), gap.mean(), gap.std())
    print(f"{name:<12}{cross.mean():>9.4f}±{cross.std():.4f}"
          f"{cv.mean():>9.4f}±{cv.std():.4f}"
          f"{gap.mean():>12.4f}±{gap.std():.4f}")

print()
print("MOABB 官方基准（session 内 5 折，9 被试均值，全 4 类）：")
print("  CSP+LDA 0.6599   MDM 0.6160   切空间+LR 0.7197")
print("我们的「同协议上限」与它们是同一种比较方式（都是 session 内），可以直接对照。")

# 相对 gap：gap / 上限，避免"水位高的方法天然 gap 小"
print()
print("相对 gap（(上限 − 跨 session) ÷ 上限），排除天花板效应：")
for name in summary:
    cross, _, cv, _, _, _ = summary[name]
    print(f"  {name:<10}{(cv - cross) / cv:>8.1%}")

# ------------------------------------------------------------------- 作图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
xs = np.arange(len(df))
w = 0.27
for i, (name, key, color) in enumerate(
        [("CSP+LDA", "csp", "#4c72b0"), ("MDM", "mdm", "#dd8452"), ("tangent space+LR", "ts", "#55a868")]):
    ax1.bar(xs + (i - 1) * w, df[f"{key}_cross"], w, label=name, color=color, alpha=0.85)
ax1.axhline(0.25, color="#888888", ls=":", lw=1.2)
ax1.text(0.02, 0.262, "chance 0.25", transform=ax1.get_yaxis_transform(), fontsize=8, color="#666")
ax1.set_xticks(xs)
ax1.set_xticklabels([f"S{s}" for s in df.subject])
ax1.set_ylabel("cross-session accuracy (4 classes)")
ax1.set_ylim(0, 1.0)
ax1.set_title("Cross-session accuracy per subject (0train → 1test)")
ax1.legend(fontsize=8, loc="upper left")
ax1.grid(axis="y", alpha=0.3)

for i, (name, key, color) in enumerate(
        [("CSP+LDA", "csp", "#4c72b0"), ("MDM", "mdm", "#dd8452"), ("tangent space+LR", "ts", "#55a868")]):
    ax2.bar(i, df[f"{key}_gap"].mean(), 0.6, color=color, alpha=0.85,
            yerr=df[f"{key}_gap"].std(), capsize=4)
    ax2.text(i, df[f"{key}_gap"].mean() + 0.004, f"{df[f'{key}_gap'].mean():.3f}",
             ha="center", fontsize=9)
ax2.set_xticks(range(3))
ax2.set_xticklabels(["CSP+LDA", "MDM", "tangent space+LR"])
ax2.set_ylabel("gap = in-session CV − cross-session")
ax2.set_title("Cross-session gap by method (mean ± SD, 9 subjects)")
ax2.grid(axis="y", alpha=0.3)

fig.tight_layout()
out = FIG / "w3_methods_compare.png"
fig.savefig(out, dpi=150)
print()
print(f"图已保存：{out}")

