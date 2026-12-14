"""W2-3 体检：把"跨 session 掉分"拆成两半。

问题：9 个被试跨 session 四分类只有 0.5949，低于文献的 0.65–0.75。
在下结论"我们的方法不行"之前，得先分清是哪种情况：

    情况 A（漂移）  ：session 内部怎么分都能到 0.75，一跨 session 就掉。
                      说明特征对 session 敏感（电极位置、阻抗、疲劳）。
    情况 B（不可分） ：连 session 内部都分不开（≈0.25，随机水平）。
                      说明这一批数据本身没有可利用的信息，或者标签/数据有问题。

所以对每个被试算三个数，用的是同一个 n_components：

    cv_train : 只在 0train 内部 5 折交叉验证
    cv_test  : 只在 1test 内部 5 折交叉验证（这才是"上限"，不是成绩）
    cross    : 0train 训练 → 1test 测试（真实成绩，已在 W2-2 算过）

    cv_test 高、cross 低  -> 情况 A，漂移
    cv_test 也低          -> 情况 B，数据或标签问题

用法：
    python w2_3_diagnose.py
    python w2_3_diagnose.py --subjects 5     # 单独看被试 5
"""

import argparse
from pathlib import Path

import mne
import moabb
import numpy as np
import pandas as pd
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

mne.set_log_level("ERROR")
SEED = 42
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE.parent.parent / "data"
CSV = BASE / "results" / "w2_csp_all_subjects.csv"


def make_pipeline(n_components):
    return Pipeline([
        ("csp", CSP(n_components=n_components, reg="ledoit_wolf",
                    log=True, norm_trace=False)),
        ("lda", LDA(solver="lsqr", shrinkage="auto")),
    ])


def cv_within(X, y, n_components):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(make_pipeline(n_components), X, y,
                             cv=cv, scoring="accuracy", n_jobs=1)
    return float(scores.mean()), float(scores.std())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="1-9")
    args = parser.parse_args()

    subs = []
    for part in args.subjects.split(","):
        if "-" in part:
            a, b = part.split("-")
            subs.extend(range(int(a), int(b) + 1))
        else:
            subs.append(int(part))

    prev = pd.read_csv(CSV).set_index("subject") if CSV.exists() else None

    moabb.set_download_dir(str(DATA_DIR))
    moabb.set_download_provider("upstream")
    dataset = BNCI2014_001()
    paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)

    rows = []
    for s in subs:
        n_comp = int(prev.loc[s, "n_components"]) if prev is not None and s in prev.index else 4
        cross = float(prev.loc[s, "acc_4class"]) if prev is not None and s in prev.index else np.nan

        X, y, meta = paradigm.get_data(dataset=dataset, subjects=[s])
        tr = (meta["session"] == "0train").to_numpy()
        te = (meta["session"] == "1test").to_numpy()

        cv_tr, sd_tr = cv_within(X[tr], y[tr], n_comp)
        cv_te, sd_te = cv_within(X[te], y[te], n_comp)

        rows.append({
            "subject": s,
            "n_comp": n_comp,
            "cv_train": cv_tr,
            "cv_test": cv_te,
            "cross": cross,
            "gap_test": cv_te - cross,
            "gap_train": cv_tr - cross,
        })
        print(f"被试 {s}: cv_train {cv_tr:.3f}±{sd_tr:.3f} | "
              f"cv_test {cv_te:.3f}±{sd_te:.3f} | cross {cross:.3f} | "
              f"漂移 {cv_te - cross:+.3f}", flush=True)

    df = pd.DataFrame(rows)
    out = BASE / "results" / "w2_diagnose.csv"
    df.to_csv(out, index=False)

    print("\n" + "=" * 78)
    print(df.round(3).to_string(index=False))
    print("=" * 78)
    print("判读：cv_test 明显高于 cross -> 漂移(情况A)；"
          "cv_test 本身接近 0.25 -> 数据不可分(情况B)")
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
