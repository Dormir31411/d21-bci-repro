"""W2-2：CSP + LDA，全 9 个被试，跨 session 评估。

每个被试独立处理，流程与 w2_1_csp_lda.py 完全一致：
    0train 训练（288 条） -> 1test 测试（288 条）
    n_components 在训练集内部用 5 折交叉验证选，测试集只预测一次。

结果写到 results/w2_csp_all_subjects.csv，供 W2-3 出汇总表和图。

用法：
    python w2_2_all_subjects.py                 # 全部 9 个被试
    python w2_2_all_subjects.py --subjects 1-3  # 只跑前三个（先试水）
    python w2_2_all_subjects.py --subjects 1,5  # 指定被试

注意：第一次跑会下载其余 8 个被试的数据（约 690 MB），
必须先开代理（SakuraCat 系统代理），pooch 不支持断点续传。
"""

import argparse
import json
import time
from pathlib import Path

import mne
import moabb
import numpy as np
import pandas as pd
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

mne.set_log_level("ERROR")
SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["feet", "left_hand", "right_hand", "tongue"]
N_COMPONENTS_GRID = [2, 4, 6, 8]


def make_pipeline(n_components):
    return Pipeline([
        ("csp", CSP(n_components=n_components, reg="ledoit_wolf",
                    log=True, norm_trace=False)),
        ("lda", LDA(solver="lsqr", shrinkage="auto")),
    ])


def parse_subjects(text):
    out = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def run_subject(subject, paradigm, dataset):
    t0 = time.time()
    X, y, meta = paradigm.get_data(dataset=dataset, subjects=[subject])

    train_mask = (meta["session"] == "0train").to_numpy()
    test_mask = (meta["session"] == "1test").to_numpy()
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    # 训练集内部选成分数
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = {}
    for n_comp in N_COMPONENTS_GRID:
        scores = cross_val_score(make_pipeline(n_comp), X_train, y_train,
                                 cv=cv, scoring="accuracy", n_jobs=1)
        cv_scores[n_comp] = float(scores.mean())
    best_n = max(cv_scores, key=lambda k: cv_scores[k])

    # 四分类
    clf = make_pipeline(best_n)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc4 = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_NAMES)

    # 左右手二分类
    two_tr = np.isin(y_train, ["left_hand", "right_hand"])
    two_te = np.isin(y_test, ["left_hand", "right_hand"])
    clf2 = make_pipeline(best_n)
    clf2.fit(X_train[two_tr], y_train[two_tr])
    acc2 = float(accuracy_score(y_test[two_te], clf2.predict(X_test[two_te])))

    row = {
        "subject": subject,
        "n_components": best_n,
        "cv_acc": cv_scores[best_n],
        "acc_4class": acc4,
        "acc_lr": acc2,
        "cv_minus_test": cv_scores[best_n] - acc4,
        "runtime_s": round(time.time() - t0, 1),
    }
    for i, name in enumerate(CLASS_NAMES):
        row[f"recall_{name}"] = float(cm[i, i] / cm[i].sum())
    row["feet_as_tongue"] = int(cm[0, 3])
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="1-9",
                        help="被试列表，如 1-9、1-3、1,4,7")
    args = parser.parse_args()
    subjects = parse_subjects(args.subjects)

    moabb.set_download_dir(str(DATA_DIR))
    moabb.set_download_provider("upstream")
    dataset = BNCI2014_001()
    paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)

    print("=" * 78)
    print(f"W2-2  CSP + LDA 跨 session，被试 {subjects}")
    print(f"数据目录 {DATA_DIR}")
    if not (DATA_DIR / "MNE-bnci-data").exists():
        print("!! 数据还没下过，这一步需要代理，否则会很慢")
    print("=" * 78)

    rows = []
    for s in subjects:
        print(f"\n--- 被试 {s} ---", flush=True)
        row = run_subject(s, paradigm, dataset)
        rows.append(row)
        print(f"  cv {row['cv_acc']:.4f} | 四分类 {row['acc_4class']:.4f} | "
              f"左右手 {row['acc_lr']:.4f} | n_comp={row['n_components']} | "
              f"{row['runtime_s']}s", flush=True)

    df = pd.DataFrame(rows)
    csv_path = RESULT_DIR / "w2_csp_all_subjects.csv"
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        old = old[~old["subject"].isin(df["subject"])]
        df = pd.concat([old, df]).sort_values("subject").reset_index(drop=True)
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    print(df[["subject", "n_components", "cv_acc", "acc_4class",
              "acc_lr", "cv_minus_test"]].to_string(index=False,
                                                    float_format="%.4f"))
    print(f"\n四分类   : {df['acc_4class'].mean():.4f} ± {df['acc_4class'].std():.4f}"
          f"   (文献 0.65–0.75)")
    print(f"左右手   : {df['acc_lr'].mean():.4f} ± {df['acc_lr'].std():.4f}")
    print(f"训练集内 : {df['cv_acc'].mean():.4f} ± {df['cv_acc'].std():.4f}")
    print(f"漂移     : {(df['cv_acc'] - df['acc_4class']).mean():.4f}  点")
    print(f"\n混淆矩阵明细（每类召回率）:")
    print(df[["subject"] + [f"recall_{n}" for n in CLASS_NAMES]]
          .to_string(index=False, float_format="%.3f"))
    print(f"\n结果已写入 {csv_path}")

    # 顺便留一份 JSON，方便以后写报告直接引用
    with open(RESULT_DIR / "w2_csp_all_subjects.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
