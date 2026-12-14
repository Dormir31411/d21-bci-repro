"""
W3-4  被试 1：三种方法的混淆矩阵并排

任务单要求 W3 给被试 1 的混淆矩阵。这里放三个，因为只有并排才能看出
"同一个被试、同一份数据，换个表示，错法是不是也变了"。

运行：
  python w3_4_confusion.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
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

np.random.seed(SEED)

SUBJECT = 1
CLASSES = ["feet", "left_hand", "right_hand", "tongue"]

w2 = pd.read_csv(RES / "w2_csp_all_subjects.csv")
n_comp = int(w2.loc[w2["subject"] == SUBJECT, "n_components"].iloc[0])

ds = BNCI2014_001()
ds.download(path=str(DATA_DIR), accept=True, verbose=False)
paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)
X, y, meta = paradigm.get_data(dataset=ds, subjects=[SUBJECT])

is_tr = (meta["session"] == "0train").to_numpy()
is_te = (meta["session"] == "1test").to_numpy()
X_tr, y_tr = X[is_tr], y[is_tr]
X_te, y_te = X[is_te], y[is_te]

cov = Covariances(estimator="lwf")
C_tr, C_te = cov.fit_transform(X_tr), cov.transform(X_te)


def confusion(true, pred):
    idx = {c: i for i, c in enumerate(CLASSES)}
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(true, pred):
        cm[idx[t], idx[p]] += 1
    return cm


models = {
    "CSP+LDA": (Pipeline([("csp", CSP(n_components=n_comp, reg="ledoit_wolf", log=True,
                                      norm_trace=False)),
                          ("lda", LinearDiscriminantAnalysis(solver="lsqr",
                                                             shrinkage="auto"))]),
                X_tr, X_te),
    "MDM": (MDM(metric="riemann"), C_tr, C_te),
    "tangent space+LR": (Pipeline([("ts", TangentSpace(metric="riemann")),
                                   ("lr", LogisticRegression(max_iter=2000,
                                                             random_state=SEED))]),
                         C_tr, C_te),
}

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
fig.subplots_adjust(wspace=0.42)
for ax, (name, (model, A, B)) in zip(axes, models.items()):
    pred = model.fit(A, y_tr).predict(B)
    cm = confusion(y_te, pred)
    row = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{row[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                    fontsize=8.5, color="white" if row[i, j] > 0.55 else "#222222")
    ax.set_xticks(range(4))
    ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(4))
    ax.set_yticklabels(CLASSES, fontsize=8.5)
    ax.set_xlabel("predicted")
    if ax is axes[0]:
        ax.set_ylabel("true")
    ax.set_title(f"{name}   acc={float((pred == y_te).mean()):.3f}", fontsize=10)

fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="row-normalised")
fig.suptitle(f"Subject {SUBJECT}, cross-session (0train -> 1test), n=288", fontsize=11)
out = FIG / "w3_confusion_subject1.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"图已保存：{out}")

