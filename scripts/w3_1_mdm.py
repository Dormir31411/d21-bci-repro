"""
W3-1  黎曼 MDM（minimum distance to mean），被试 1。

MDM 的思路最简单：每类算一个"协方差矩阵的中心"，新试次归到最近的中心。
它不用训练分类器，只算平均和距离 —— 所以它是检验"黎曼距离本身有没有用"的干净对照。

为了和 W2 的 CSP+LDA 比，这里算同样的两个数：
  cross   ：0train 拟合 → 1test 预测（跨 session，真实成绩）
  cv_test ：只在 1test 内部 5 折 CV（同协议上限，用来算 gap）

运行：
  python w3_1_mdm.py
"""

import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import mne
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

from pyriemann.estimation import Covariances
from pyriemann.classification import MDM

try:
    from pyriemann.geometry.distance import distance_riemann
    from pyriemann.geometry.mean import mean_covariance
except ImportError:  # 老版本 pyriemann
    from pyriemann.utils.distance import distance_riemann
    from pyriemann.utils.mean import mean_covariance

mne.set_log_level("ERROR")

SEED = 42
SUBJECT = 1
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"

np.random.seed(SEED)

# ---------------------------------------------------------------- 1. 取数据
print("=" * 68)
print("1. 取数据")
print("=" * 68)

ds = BNCI2014_001()
ds.download(path=str(DATA_DIR), accept=True, verbose=False)

# 和 W2 完全一样的预处理：8–30 Hz、0–4 s、22 个 EEG 通道
paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)
X, y, meta = paradigm.get_data(dataset=ds, subjects=[SUBJECT])

is_train = (meta["session"] == "0train").to_numpy()
is_test = (meta["session"] == "1test").to_numpy()

X_tr, y_tr = X[is_train], y[is_train]
X_te, y_te = X[is_test], y[is_test]

print(f"被试 {SUBJECT}：训练 {X_tr.shape}  测试 {X_te.shape}")

# ------------------------------------------------- 2. 曲线 → 协方差矩阵
print()
print("=" * 68)
print("2. 把每次试次压成一个 22x22 的协方差矩阵")
print("=" * 68)

cov = Covariances(estimator="lwf")  # lwf = Ledoit-Wolf 收缩，和 CSP 那里同一个估计器
C_tr = cov.fit_transform(X_tr)
C_te = cov.transform(X_te)
print(f"协方差张量：训练 {C_tr.shape}  测试 {C_te.shape}")
print("（试次, 通道, 通道）—— 每个试次从 22x1001 个数字变成 22x22 个数字")

# ------------------------------------------------------------- 3. 跨 session
print()
print("=" * 68)
print("3. 跨 session：用 0train 的 288 条拟合，预测 1test 的 288 条")
print("=" * 68)

t0 = time.time()
mdm = MDM(metric="riemann", n_jobs=1)
mdm.fit(C_tr, y_tr)
pred = mdm.predict(C_te)
acc_cross = float((pred == y_te).mean())
elapsed = time.time() - t0

print(f"四分类准确率：{acc_cross:.4f}   （随机水平 0.25，W2 的 CSP+LDA 是 0.6806）")
print(f"耗时 {elapsed:.1f} 秒（比 CSP+LDA 快，因为没有训练，只算了 4 个中心）")

# ------------------------------------------------------ 4. 同协议上限
print()
print("=" * 68)
print("4. 同协议上限：只在 1test 内部做 5 折 CV")
print("=" * 68)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = []
for k, (tr, te) in enumerate(skf.split(C_te, y_te), 1):
    m = MDM(metric="riemann", n_jobs=1).fit(C_te[tr], y_te[tr])
    folds.append(float((m.predict(C_te[te]) == y_te[te]).mean()))
cv_test = float(np.mean(folds))
print(f"5 折各轮准确率：{['%.3f' % f for f in folds]}")
print(f"均值：{cv_test:.4f}")

# ---------------------------------------------------------- 5. 混淆矩阵
print()
print("=" * 68)
print("5. 混淆矩阵（跨 session 那次预测）")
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
    rec = row[idx[c]] / row.sum()
    print(f"{c:>12}" + "".join(f"{v:>12d}" for v in row) + f"{rec:>10.3f}")

# --------------------------------------------------------------- 6. 小结
print()
print("=" * 68)
print("6. 小结")
print("=" * 68)
print(f"MDM 跨 session ：{acc_cross:.4f}")
print(f"MDM 同协议上限 ：{cv_test:.4f}")
print(f"gap            ：{cv_test - acc_cross:+.4f}  (={(cv_test - acc_cross) * 100:.1f} 个百分点)")
print(f"CSP+LDA 跨 session（W2）：0.6806")
print(f"两者之差        ：{acc_cross - 0.6806:+.4f}")
print()
print("MOABB 官方基准（session 内 5 折，全 4 类）：MDM 0.6160，CSP+LDA 0.6599")
print("注意：那是 session 内的数，和我们的 cv_test 才是同一种比较方式。")
