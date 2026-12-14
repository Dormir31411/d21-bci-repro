"""W5：训练 trial 数匹配后的 gap 敏感性分析（P2 第 1 条）。

问题：原 gap 用的是「1test 内 5 折 CV」——每折训练集约 230 条；
跨 session 则用完整 288 条 0train 训练。训练量不同，gap 里就混了训练量差异。

做法：把跨 session 的训练集按类别分层下采样到 230 条（五折平均训练量 230.4，近似匹配），
重训三个方法、在完整 1test 上测试，重复 10 次（不同子集），取均值。

只读原数据；不改任何已有 results/*.csv。
输出：
    results/w5_matched_gap.csv    每被试 × 每次重复
    results/w5_matched_gap.md     汇总与方法说明
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

import mne
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

mne.set_log_level("ERROR")

SEED = 42
N_REPS = 10
TARGET = 230  # 288 * 4/5 = 230.4
CLASSES = ["feet", "left_hand", "right_hand", "tongue"]

ROOT = Path(__file__).resolve().parent.parent    # 仓库根目录
DATA_DIR = ROOT.parent.parent / "data"           # 仓库根目录上两级下的 data（即 ../../data）
RES = ROOT / "results"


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


def stratified_subsample(y, target, rng):
    """按类别分层抽 target 条；每类 57 或 58 条（target=230 时）。"""
    base = target // len(CLASSES)
    extra = target - base * len(CLASSES)
    sizes = [base] * len(CLASSES)
    for i in rng.choice(len(CLASSES), size=extra, replace=False):
        sizes[i] += 1
    idx = []
    for c, n in zip(CLASSES, sizes):
        pool = np.where(y == c)[0]
        idx.extend(rng.choice(pool, size=min(n, len(pool)), replace=False))
    return np.array(idx)


def main():
    w2 = pd.read_csv(RES / "w2_csp_all_subjects.csv")
    n_comp = dict(zip(w2["subject"], w2["n_components"]))
    w3 = pd.read_csv(RES / "w3_three_methods.csv")
    cv = dict(zip(w3["subject"], zip(w3["csp_cv"], w3["mdm_cv"], w3["ts_cv"])))

    mne.set_log_level("ERROR")
    import moabb
    moabb.set_download_dir(str(DATA_DIR))
    moabb.set_download_provider("upstream")
    ds = BNCI2014_001()
    paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)

    rows = []
    summary = []
    for s in range(1, 10):
        t0 = time.time()
        X, y, meta = paradigm.get_data(dataset=ds, subjects=[s])
        is_tr = (meta["session"] == "0train").to_numpy()
        is_te = (meta["session"] == "1test").to_numpy()
        X_tr, y_tr = X[is_tr], y[is_tr]
        X_te, y_te = X[is_te], y[is_te]

        cov = Covariances(estimator="lwf")
        C_tr = cov.fit_transform(X_tr)
        C_te = cov.transform(X_te)

        # 原口径（288 条训练），用于与 w3 对照
        n = int(n_comp[s])
        csp_full = float((make_csp(n).fit(X_tr, y_tr).predict(X_te) == y_te).mean())
        mdm_full = float((MDM(metric="riemann").fit(C_tr, y_tr).predict(C_te) == y_te).mean())
        ts_full = float((make_ts().fit(C_tr, y_tr).predict(C_te) == y_te).mean())

        for rep in range(N_REPS):
            rng = np.random.default_rng(SEED + 1000 * s + rep)
            idx = stratified_subsample(y_tr, TARGET, rng)
            csp_m = float((make_csp(n).fit(X_tr[idx], y_tr[idx]).predict(X_te) == y_te).mean())
            mdm_m = float((MDM(metric="riemann").fit(C_tr[idx], y_tr[idx]).predict(C_te) == y_te).mean())
            ts_m = float((make_ts().fit(C_tr[idx], y_tr[idx]).predict(C_te) == y_te).mean())
            rows.append(dict(subject=s, rep=rep, n_train=int(len(idx)),
                             csp_matched=csp_m, mdm_matched=mdm_m, ts_matched=ts_m))

        df_s = pd.DataFrame([r for r in rows if r["subject"] == s])
        csp_mean = df_s["csp_matched"].mean()
        mdm_mean = df_s["mdm_matched"].mean()
        ts_mean = df_s["ts_matched"].mean()
        csp_cv, mdm_cv, ts_cv = cv[s]
        summary.append(dict(
            subject=s,
            csp_cross_full=csp_full, mdm_cross_full=mdm_full, ts_cross_full=ts_full,
            csp_cross_matched=csp_mean, mdm_cross_matched=mdm_mean, ts_cross_matched=ts_mean,
            csp_cv=float(csp_cv), mdm_cv=float(mdm_cv), ts_cv=float(ts_cv),
            csp_gap_orig=float(csp_cv - csp_full), mdm_gap_orig=float(mdm_cv - mdm_full),
            ts_gap_orig=float(ts_cv - ts_full),
            csp_gap_matched=float(csp_cv - csp_mean), mdm_gap_matched=float(mdm_cv - mdm_mean),
            ts_gap_matched=float(ts_cv - ts_mean),
        ))
        print(f"被试 {s}: 匹配后跨 session CSP {csp_mean:.3f} / MDM {mdm_mean:.3f} / "
              f"TS {ts_mean:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(RES / "w5_matched_gap.csv", index=False)
    sm = pd.DataFrame(summary)
    sm.to_csv(RES / "w5_matched_gap_subject.csv", index=False)

    lines = []
    lines.append("# W5 训练量匹配后的 gap（敏感性分析）\n")
    lines.append(f"- 匹配方式：0train 按类别分层下采样到 {TARGET} 条（与 1test 内 5 折每折训练量一致）")
    lines.append(f"- 重复：{N_REPS} 次，不同随机子集；超参与 n_components 固定，不重选")
    lines.append("- 口径：匹配后的跨 session 准确率 vs 原 1test 内 5 折 CV（同一折划分）\n")
    lines.append("| 方法 | 原跨 session | 匹配后跨 session | 原 gap | 匹配后 gap | 变化 |")
    lines.append("|---|---|---|---|---|---|")
    for name, key in [("CSP+LDA", "csp"), ("MDM", "mdm"), ("切空间+LR", "ts")]:
        full = sm[f"{key}_cross_full"].mean()
        matched = sm[f"{key}_cross_matched"].mean()
        gap_o = sm[f"{key}_gap_orig"].mean()
        gap_m = sm[f"{key}_gap_matched"].mean()
        lines.append(f"| {name} | {full:.4f} | {matched:.4f} | {gap_o:.4f} | {gap_m:.4f} | {gap_m - gap_o:+.4f} |")
    lines.append("")
    lines.append("注：10 次重复只用于估计子集抽样波动；被试层面仍是 n=9；"
                 "匹配后 gap 不是原 gap 的替代，两者应并列报告。")
    (RES / "w5_matched_gap.md").write_text("\n".join(lines), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
