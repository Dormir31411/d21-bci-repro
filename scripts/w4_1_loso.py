"""
W4-1  留一被试（leave-one-subject-out, LOSO）

前三个基线都是"同一个人、换一次记录"（跨 session）。
LOSO 问的是另一个问题：**换一个人还认不认得出**——训练时完全没见过这个被试。

协议（严格，不给任何偷看的机会）：
  第 k 折：训练 = 其余 8 个被试的 0train（第一次记录）
          测试 = 第 k 个被试的 1test（第二次记录，且训练时从没见过这个人）
  为了把"换人"和"换记录"分开，额外报一个：
          测试 = 第 k 个被试的 0train（同一次记录，只剩"换人"这一个变量）

四个数字放一起才有意义：
  跨 session（同人）  0.595   ← W2 已有
  同 session（同人）  0.692   ← W2 已有（1test 内部 5 折）
  LOSO（换人 + 换记录）  ?
  LOSO（换人，不换记录） ?

运行：
  python w4_1_loso.py            # 约 100–150 秒

（早期版本会把 9 个被试的特征缓存成 npz，实测 844 MB 而重新载入只要 18 秒，
  已去掉——缓存比重新算还贵，属于典型的过度优化。）
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import mne
from mne.decoding import CSP
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

mne.set_log_level("ERROR")

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

np.random.seed(SEED)

SUBJECTS = list(range(1, 10))
N_CSP = 8  # 成分数固定，避免每折单独调参导致不可比


def make_csp():
    return Pipeline([
        ("csp", CSP(n_components=N_CSP, reg="ledoit_wolf", log=True, norm_trace=False)),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


def make_ts():
    return Pipeline([
        ("ts", TangentSpace(metric="riemann")),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def load_all():
    """返回 dict: subject -> {0train: (X,y), 1test: (X,y)}"""
    ds = BNCI2014_001()
    ds.download(path=str(DATA_DIR), accept=True, verbose=False)
    paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)

    out = {}
    for s in SUBJECTS:
        t0 = time.time()
        X, y, meta = paradigm.get_data(dataset=ds, subjects=[s])
        out[s] = {}
        for sess in ("0train", "1test"):
            m = (meta["session"] == sess).to_numpy()
            out[s][sess] = (X[m], y[m])
        print(f"  被试 {s} 载入完成 {out[s]['0train'][0].shape} ({time.time() - t0:.0f}s)", flush=True)
    return out


def main():
    print("=" * 70)
    print("1. 载入 9 个被试（两个 session）")
    print("=" * 70)
    data = load_all()

    # 全体 0train 拼在一起，用于训练"跨被试"模型
    X_all = np.concatenate([data[s]["0train"][0] for s in SUBJECTS])
    y_all = np.concatenate([data[s]["0train"][1] for s in SUBJECTS])
    subj_all = np.concatenate([[s] * len(data[s]["0train"][1]) for s in SUBJECTS])

    print(f"\n全部训练数据：{X_all.shape}（9 人 × 288 条 × 22 通道 × 1001 点）")

    # 协方差只算一次（MDM 用不上，但切空间要用）
    print("\n计算全体协方差……", flush=True)
    t0 = time.time()
    cov = Covariances(estimator="lwf")
    C_all = cov.fit_transform(X_all)
    print(f"  完成 {C_all.shape}（{time.time() - t0:.0f}s）")

    rows = []
    for s in SUBJECTS:
        t0 = time.time()
        tr = subj_all != s          # 其余 8 人
        X_tr, y_tr = X_all[tr], y_all[tr]
        C_tr = C_all[tr]

        X_te_test, y_te_test = data[s]["1test"]   # 换人 + 换记录
        X_te_train, y_te_train = data[s]["0train"]  # 只有换人
        C_te_test = cov.transform(X_te_test)
        C_te_train = cov.transform(X_te_train)

        # ---- CSP+LDA
        m = make_csp().fit(X_tr, y_tr)
        csp_cs = float((m.predict(X_te_test) == y_te_test).mean())
        csp_ss = float((m.predict(X_te_train) == y_te_train).mean())

        # ---- 切空间+LR
        m2 = make_ts().fit(C_tr, y_tr)
        ts_cs = float((m2.predict(C_te_test) == y_te_test).mean())
        ts_ss = float((m2.predict(C_te_train) == y_te_train).mean())

        rows.append(dict(subject=s, csp_loso_cs=csp_cs, csp_loso_ss=csp_ss,
                         ts_loso_cs=ts_cs, ts_loso_ss=ts_ss,
                         runtime_s=round(time.time() - t0, 1)))
        r = rows[-1]
        print(f"被试 {s}（留出）: CSP {csp_cs:.3f}/{csp_ss:.3f}   "
              f"TS {ts_cs:.3f}/{ts_ss:.3f}   ({r['runtime_s']:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES / "w4_loso.csv", index=False)

    print()
    print("=" * 70)
    print("汇总（格式：跨 session 那组 / 同 session 那组）")
    print("=" * 70)
    print(f"{'':<14}{'LOSO 换人+换记录':>22}{'LOSO 只换人':>18}")
    for name, a, b in [("CSP+LDA", "csp_loso_cs", "csp_loso_ss"),
                       ("切空间+LR", "ts_loso_cs", "ts_loso_ss")]:
        print(f"{name:<14}{df[a].mean():>14.4f}±{df[a].std():.4f}{df[b].mean():>12.4f}±{df[b].std():.4f}")

    print()
    print("对照（同一个人，来自 W2 / W3）：")
    print("  CSP+LDA   跨 session 0.5949 / 同 session 0.6918")
    print("  切空间+LR  跨 session 0.6701 / 同 session 0.7439")
    print()
    print("读法：")
    print("  「只换人」那一列 vs 上面的「同 session」→ 换人损失多少")
    print("  「换人+换记录」那一列 vs 上面的「跨 session」→ 再叠加换记录的损失")


if __name__ == "__main__":
    main()
