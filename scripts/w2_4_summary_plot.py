"""W2-4：把 W2 的结果画成两张图，写报告直接用。

左图：每个被试两根信息
    - 柱子：跨 session 真实成绩（0train 训练 -> 1test 测试）
    - 圆点：1test 内部 5 折交叉验证（"如果 session 不漂，能到多少"）
    两点连线，长度就是漂移吃掉的分数。
    两条参考线：0.25 随机水平 / 0.66 MOABB 基准里 CSP+LDA 的 session 内成绩。

右图：9 个被试合在一起的混淆矩阵（按行归一化），
    看错误到底集中在哪两类之间。

顺带把 9 个被试的预测重新算一遍（约 2 分钟），
因为 w2_2 只存了召回率，没存整个混淆矩阵。

用法：
    python w2_4_summary_plot.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import moabb
import numpy as np
import pandas as pd
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

mne.set_log_level("ERROR")
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE.parent.parent / "data"
RES = BASE / "results"
FIG = BASE / "figs"
FIG.mkdir(exist_ok=True)

CLASS_NAMES = ["feet", "left_hand", "right_hand", "tongue"]
CHANCE = 0.25
MOABB_CSP_SESSION = 0.6599  # MOABB 官方基准表，2a 全 4 类，CSP+LDA，session 内


def make_pipeline(n_components):
    return Pipeline([
        ("csp", CSP(n_components=n_components, reg="ledoit_wolf",
                    log=True, norm_trace=False)),
        ("lda", LDA(solver="lsqr", shrinkage="auto")),
    ])


def collect_confusion(subjects, paradigm, dataset, df):
    cm_total = np.zeros((4, 4), dtype=int)
    for s in subjects:
        n_comp = int(df.loc[df.subject == s, "n_components"].iloc[0])
        X, y, meta = paradigm.get_data(dataset=dataset, subjects=[s])
        tr = (meta["session"] == "0train").to_numpy()
        te = (meta["session"] == "1test").to_numpy()
        clf = make_pipeline(n_comp)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        cm_total += confusion_matrix(y[te], pred, labels=CLASS_NAMES)
        print(f"  被试 {s} 混淆已累计", flush=True)
    return cm_total


def main():
    df = pd.read_csv(RES / "w2_csp_all_subjects.csv").sort_values("acc_4class")
    diag_path = RES / "w2_diagnose.csv"
    diag = pd.read_csv(diag_path).set_index("subject") if diag_path.exists() else None

    moabb.set_download_dir(str(DATA_DIR))
    paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)
    dataset = BNCI2014_001()
    print("重新计算 9 个被试的预测，用于合并混淆矩阵……")
    cm = collect_confusion(df.subject.tolist(), paradigm, dataset, df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    xs = np.arange(len(df))
    ax1.bar(xs, df.acc_4class, width=0.55, color="#c9d6e5",
            edgecolor="#5b7fa6", label="cross-session (actual)")
    if diag is not None:
        cv_test = [diag.loc[s, "cv_test"] for s in df.subject]
        ax1.vlines(xs, df.acc_4class, cv_test, color="#d1495b", lw=1.4, zorder=3)
        ax1.scatter(xs, cv_test, s=42, color="#d1495b", zorder=4,
                    label="in-session 5-fold CV (upper bound)")
    ax1.axhline(CHANCE, color="#888888", ls=":", lw=1.2)
    ax1.text(0.55, CHANCE + 0.012, "chance 0.25", ha="left",
             fontsize=8, color="#666666")
    ax1.axhline(MOABB_CSP_SESSION, color="#2a9d8f", ls="--", lw=1.2)
    ax1.text(0.55, MOABB_CSP_SESSION + 0.012,
             "MOABB CSP+LDA, in-session 0.66", ha="left", fontsize=8,
             color="#2a9d8f")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"S{s}" for s in df.subject])
    ax1.set_ylim(0.15, 0.95)
    ax1.set_ylabel("four-class accuracy")
    ax1.set_title("CSP+LDA, cross-session vs in-session upper bound", fontsize=10)
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(axis="y", alpha=0.25)

    mean_cross = df.acc_4class.mean()
    ax1.text(0.98, 0.03, f"mean cross-session {mean_cross:.3f}"
             + (f"\nmean in-session   {diag.cv_test.mean():.3f}"
                f"\ndrift             {diag.cv_test.mean() - mean_cross:+.3f}"
                if diag is not None else ""),
             transform=ax1.transAxes, fontsize=8, va="bottom", ha="right",
             bbox=dict(fc="white", ec="#cccccc", alpha=0.9))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax2.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax2.set_xticks(range(4))
    ax2.set_yticks(range(4))
    ax2.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=8)
    ax2.set_yticklabels(CLASS_NAMES, fontsize=8)
    for i in range(4):
        for j in range(4):
            ax2.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})",
                     ha="center", va="center", fontsize=7,
                     color="white" if cm_norm[i, j] > 0.55 else "#333333")
    ax2.set_xlabel("predicted")
    ax2.set_ylabel("true")
    ax2.set_title("Confusion, 9 subjects pooled (row-normalised)", fontsize=10)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out = FIG / "w2_csp_summary.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"\n图已保存：{out}")

    print("\n合并混淆矩阵（行=真实，列=预测，括号内为归一化）：")
    for i, name in enumerate(CLASS_NAMES):
        row = "  ".join(f"{cm[i, j]:4d} ({cm_norm[i, j]:.2f})" for j in range(4))
        print(f"  {name:11s} {row}")

    print("\n每类召回率（9 人合并）：")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:11s} {cm_norm[i, i]:.3f}")

    off = cm_norm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    print(f"\n最大的一处错误：{CLASS_NAMES[i]} 被判成 {CLASS_NAMES[j]}"
          f"，占该类 {off[i, j]:.2f}（{cm[i, j]} 条）")


if __name__ == "__main__":
    main()



