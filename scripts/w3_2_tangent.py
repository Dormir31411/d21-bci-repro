"""
W3-2  切空间 + 逻辑回归（tangent space + logistic regression），被试 1。

做法和 MDM 的区别只有一步：
  MDM      ：直接在弯曲空间里量距离，比谁近。
  切空间法 ：先选一个参考点（所有训练试次的黎曼均值），把每个协方差矩阵
             投影到该点的切平面上——相当于把球面在该点"摊平"成一个平面，
             摊平后每个试次变成一个向量，再丢给普通的线性分类器。

运行：
  python w3_2_tangent.py
"""

import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

import mne
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

mne.set_log_level("ERROR")

SEED = 42
SUBJECT = 1
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"

np.random.seed(SEED)


def make_clf():
    """切空间 + 逻辑回归。C 用 sklearn 默认，不做调参——调参需要另一层 CV，W4 再说。"""
    return Pipeline([
        ("ts", TangentSpace(metric="riemann")),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


# ---------------------------------------------------------------- 1. 取数据
print("=" * 68)
print("1. 取数据（和 W2、W3-1 完全相同的预处理）")
print("=" * 68)

ds = BNCI2014_001()
ds.download(path=str(DATA_DIR), accept=True, verbose=False)

paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)
X, y, meta = paradigm.get_data(dataset=ds, subjects=[SUBJECT])

is_train = (meta["session"] == "0train").to_numpy()
is_test = (meta["session"] == "1test").to_numpy()

X_tr, y_tr = X[is_train], y[is_train]
X_te, y_te = X[is_test], y[is_test]

cov = Covariances(estimator="lwf")
C_tr = cov.fit_transform(X_tr)
C_te = cov.transform(X_te)
print(f"训练 {C_tr.shape}  测试 {C_te.shape}")

# ------------------------------------------------------------- 2. 跨 session
print()
print("=" * 68)
print("2. 跨 session：0train 拟合 → 1test 预测")
print("=" * 68)

t0 = time.time()
clf = make_clf().fit(C_tr, y_tr)
pred = clf.predict(C_te)
acc_cross = float((pred == y_te).mean())
print(f"四分类准确率：{acc_cross:.4f}")
print(f"耗时 {time.time() - t0:.1f} 秒")
print("（对比：CSP+LDA 0.6806，MDM 0.6979）")

# ------------------------------------------------------------- 3. 同协议上限
print()
print("=" * 68)
print("3. 同协议上限：只在 1test 内部做 5 折 CV")
print("=" * 68)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = []
for tr, te in skf.split(C_te, y_te):
    m = make_clf().fit(C_te[tr], y_te[tr])
    folds.append(float((m.predict(C_te[te]) == y_te[te]).mean()))
cv_test = float(np.mean(folds))
print(f"5 折各轮：{['%.3f' % f for f in folds]}")
print(f"均值：{cv_test:.4f}")
print("（对比：CSP+LDA 0.719，MDM 0.7467）")

# -------------------------------------------------------------- 4. 混淆矩阵
print()
print("=" * 68)
print("4. 混淆矩阵（跨 session）")
print("=" * 68)

classes = sorted(set(y_te))
idx = {c: i for i, c in enumerate(classes)}
cm = np.zeros((len(classes), len(classes)), dtype=int)
for t, p in zip(y_te, pred):
    cm[idx[t], idx[p]] += 1

print("行 = 真实，列 = 预测")
print(f"{'':>12}" + "".join(f"{c:>12}" for c in classes) + f"{'召回率':>10}")
for c in classes:
    row = cm[idx[c]]
    print(f"{c:>12}" + "".join(f"{v:>12d}" for v in row) + f"{row[idx[c]] / row.sum():>10.3f}")

# --------------------------------------------------------------- 5. 三方法对照
print()
print("=" * 68)
print("5. 被试 1：三个方法放一起")
print("=" * 68)
rows = [
    ("CSP+LDA",  0.6806, 0.7190),
    ("MDM",      0.6979, 0.7467),
    ("切空间+LR", acc_cross, cv_test),
]
print(f"{'方法':<12}{'跨 session':>12}{'同协议上限':>14}{'gap':>10}")
for name, cross, cv in rows:
    print(f"{name:<12}{cross:>12.4f}{cv:>14.4f}{cv - cross:>+10.4f}")
print()
print("gap = 同协议上限 − 跨 session。gap 大 = 这个特征表示对 session 差异更敏感。")
