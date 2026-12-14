"""W2-1：CSP + LDA，被试 1，跨 session 评估（0train 训练 / 1test 测试）。

规矩（任务单硬约束）：
    1. 绝不在 trial 层面随机切分；训练集、测试集按 session 整块分开。
    2. 测试集只碰一次：n_components 在训练集内部用 5 折交叉验证选。
    3. 随机种子固定为 42。

运行：
    python w2_1_csp_lda.py
"""

from pathlib import Path

import mne
import moabb
import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

mne.set_log_level("ERROR")   # CSP 每次 fit 都会刷一堆日志，关掉它
SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
moabb.set_download_dir(str(DATA_DIR))
moabb.set_download_provider("upstream")

CLASS_NAMES = ["feet", "left_hand", "right_hand", "tongue"]  # np.unique 排序后的顺序


def make_pipeline(n_components):
    return Pipeline([
        ("csp", CSP(n_components=n_components, reg="ledoit_wolf",
                    log=True, norm_trace=False)),
        ("lda", LDA(solver="lsqr", shrinkage="auto")),
    ])


# --------------------------------------------------------------------------
# 1. 取数据（8–30 Hz，cue 后 0–4 秒），按 session 整块切分
# --------------------------------------------------------------------------
ds = BNCI2014_001()
paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)
X, y, meta = paradigm.get_data(dataset=ds, subjects=[1])

train_mask = (meta["session"] == "0train").to_numpy()
test_mask = (meta["session"] == "1test").to_numpy()

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("=" * 68)
print("1. 数据与切分")
print("=" * 68)
print(f"X 形状            : {X.shape}   (试次, 通道, 时间点)")
print(f"训练集 (0train)   : {X_train.shape[0]} 条")
print(f"测试集 (1test)    : {X_test.shape[0]} 条")
print("\n四类的试次数（注意：moabb 1.7.2 的 y 是字符串标签，不是 1..4）:")
for name in CLASS_NAMES:
    print(f"  {name:12s} 训练 {(y_train == name).sum():3d} 条"
          f" / 测试 {(y_test == name).sum():3d} 条")

# --------------------------------------------------------------------------
# 2. 在训练集内部选 CSP 成分数（测试集不参与）
# --------------------------------------------------------------------------
print("\n" + "=" * 68)
print("2. 训练集内部 5 折交叉验证，选 CSP 成分数")
print("=" * 68)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_scores = {}
for n_comp in [2, 4, 6, 8]:
    pipe = make_pipeline(n_comp)
    scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                             scoring="accuracy", n_jobs=1)
    cv_scores[n_comp] = (scores.mean(), scores.std())
    print(f"  n_components={n_comp}: {scores.mean():.4f} ± {scores.std():.4f}")

best_n = max(cv_scores, key=lambda k: cv_scores[k][0])
print(f"\n选中 n_components = {best_n}")

# --------------------------------------------------------------------------
# 3. 用全部训练集重训，然后在测试集上评估（只此一次）
# --------------------------------------------------------------------------
print("\n" + "=" * 68)
print("3. 测试集评估（跨 session，模型没见过 1test）")
print("=" * 68)

clf = make_pipeline(best_n)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"四分类准确率     : {acc:.4f}   (随机水平 0.25)")
print(f"错误率           : {1 - acc:.4f}")

cm = confusion_matrix(y_test, y_pred, labels=np.unique(y))
print("\n混淆矩阵（行=真实，列=预测）:")
print("            " + "".join(f"{n:>12s}" for n in CLASS_NAMES))
for i, name in enumerate(CLASS_NAMES):
    row = "".join(f"{v:>12d}" for v in cm[i])
    recall = cm[i, i] / cm[i].sum()
    print(f"{name:12s}" + row + f"   召回率 {recall:.3f}")

print("\n每类召回率（这一类的试次里认得出来多少）:")
for i, name in enumerate(CLASS_NAMES):
    recall = cm[i, i] / cm[i].sum()
    print(f"  {name:12s} {recall:.3f}")

# --------------------------------------------------------------------------
# 4. 左右手二分类（最容易的一对，单独看）
# --------------------------------------------------------------------------
print("\n" + "=" * 68)
print("4. 只看左右手两类（子集重训，同样按 session 切分）")
print("=" * 68)

two_train = np.isin(y_train, ["left_hand", "right_hand"])
two_test = np.isin(y_test, ["left_hand", "right_hand"])
clf2 = make_pipeline(best_n)
clf2.fit(X_train[two_train], y_train[two_train])
pred2 = clf2.predict(X_test[two_test])
acc2 = accuracy_score(y_test[two_test], pred2)
print(f"左右手二分类准确率: {acc2:.4f}   (随机水平 0.50, 共 "
      f"{two_test.sum()} 条测试样本)")

print("\nW2-1 完成。把上面的数字贴回去，下一步做全 9 个被试。")
