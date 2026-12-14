"""V2: subject-wise Riemannian mean recentering under the fixed W4 LOSO protocol."""

import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from pyriemann.estimation import Covariances
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import mean_covariance
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

mne.set_log_level("ERROR")

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
RES = ROOT / "results"
SUBJECTS = list(range(1, 10))

np.random.seed(SEED)


def make_ts():
    return Pipeline([
        ("ts", TangentSpace(metric="riemann")),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def recenter(covariances):
    reference = mean_covariance(covariances, metric="riemann")
    transform = invsqrtm(reference)
    aligned = transform @ covariances @ transform.T
    return 0.5 * (aligned + aligned.transpose(0, 2, 1))


def paired_sign_flip_p(differences):
    differences = np.asarray(differences, dtype=float)
    observed = abs(float(differences.mean()))
    n = len(differences)
    extreme = 0
    for bits in range(1 << n):
        signs = np.array([1 if bits & (1 << i) else -1 for i in range(n)])
        statistic = abs(float((differences * signs).mean()))
        extreme += statistic >= observed - 1e-12
    return extreme / (1 << n)


def accuracy(model, covariances, labels):
    return float((model.predict(covariances) == labels).mean())


def load_all():
    dataset = BNCI2014_001()
    dataset.download(path=str(DATA_DIR), accept=True, verbose=False)
    paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)
    data = {}
    for subject in SUBJECTS:
        started = time.time()
        X, y, meta = paradigm.get_data(dataset=dataset, subjects=[subject])
        data[subject] = {}
        for session in ("0train", "1test"):
            mask = (meta["session"] == session).to_numpy()
            data[subject][session] = (X[mask], y[mask])
        print(f"被试 {subject} 载入完成 ({time.time() - started:.0f}s)", flush=True)
    return data


def main():
    started_all = time.time()
    data = load_all()
    X_all = np.concatenate([data[s]["0train"][0] for s in SUBJECTS])
    y_all = np.concatenate([data[s]["0train"][1] for s in SUBJECTS])
    subject_all = np.concatenate([
        np.full(len(data[s]["0train"][1]), s) for s in SUBJECTS
    ])

    cov = Covariances(estimator="lwf")
    C_all = cov.fit_transform(X_all)
    C_target = {}
    for subject in SUBJECTS:
        C_target[subject] = {
            session: cov.transform(data[subject][session][0])
            for session in ("0train", "1test")
        }

    saved = pd.read_csv(RES / "w4_loso.csv").set_index("subject")
    baseline = {}
    max_baseline_difference = 0.0
    for subject in SUBJECTS:
        train = subject_all != subject
        model = make_ts().fit(C_all[train], y_all[train])
        cs = accuracy(model, C_target[subject]["1test"], data[subject]["1test"][1])
        ss = accuracy(model, C_target[subject]["0train"], data[subject]["0train"][1])
        baseline[subject] = {"cs": cs, "ss": ss}
        differences = [
            abs(cs - float(saved.loc[subject, "ts_loso_cs"])),
            abs(ss - float(saved.loc[subject, "ts_loso_ss"])),
        ]
        max_baseline_difference = max(max_baseline_difference, *differences)
        print(f"被试 {subject} 基线核验: CS {cs:.6f} / SS {ss:.6f}", flush=True)
    if max_baseline_difference > 1e-12:
        raise RuntimeError(
            f"原 LOSO 基线不一致，最大差 {max_baseline_difference:.3g}；停止实验"
        )
    print("原 LOSO 基线逐被试一致，开始重居中", flush=True)

    C_aligned_all = np.empty_like(C_all)
    C_aligned_target = {}
    for subject in SUBJECTS:
        source = subject_all == subject
        C_aligned_all[source] = recenter(C_all[source])
        C_aligned_target[subject] = {}
        for session in ("0train", "1test"):
            C_aligned_target[subject][session] = recenter(C_target[subject][session])
        print(f"被试 {subject} 协方差重居中完成", flush=True)

    rows = []
    for subject in SUBJECTS:
        started = time.time()
        train = subject_all != subject
        model = make_ts().fit(C_aligned_all[train], y_all[train])
        aligned_cs = accuracy(
            model, C_aligned_target[subject]["1test"], data[subject]["1test"][1]
        )
        aligned_ss = accuracy(
            model, C_aligned_target[subject]["0train"], data[subject]["0train"][1]
        )
        rows.append({
            "subject": subject,
            "baseline_cs": baseline[subject]["cs"],
            "aligned_cs": aligned_cs,
            "delta_cs": aligned_cs - baseline[subject]["cs"],
            "baseline_ss": baseline[subject]["ss"],
            "aligned_ss": aligned_ss,
            "delta_ss": aligned_ss - baseline[subject]["ss"],
            "n_source_train": int(train.sum()),
            "n_target_test": len(data[subject]["1test"][1]),
            "runtime_s": round(time.time() - started, 1),
        })
        print(
            f"被试 {subject} 重居中: CS {aligned_cs:.6f} / SS {aligned_ss:.6f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(RES / "v2_recenter_subject.csv", index=False)
    delta = df["delta_cs"].to_numpy()
    p_value = paired_sign_flip_p(delta)
    positive = int((delta > 0).sum())
    negative = int((delta < 0).sum())
    zero = int((delta == 0).sum())

    lines = [
        "# V2 按被试黎曼均值重居中：LOSO 结果",
        "",
        "本文件按 `V2_PROTOCOL.md` 的预设方案生成。未改变原始数据、模型、超参数、训练试次数或 LOSO 划分。",
        "",
        f"- 原基线逐被试复核：通过；与 `w4_loso.csv` 最大绝对差为 {max_baseline_difference:.3g}",
        "- 重居中：每个被试、每个 session 分别估计黎曼均值，仅使用协方差，不使用目标标签",
        "- 协议边界：目标 session 协方差在预测前参与变换，因此对齐条件使用无标签目标数据，属于适应性/直推式评估",
        f"- 总运行时间：{time.time() - started_all:.1f} s",
        "",
        "## 主结果：换人 + 换记录（`1test`）",
        "",
        "| 条件 | 9 被试准确率（均值 ± SD） |",
        "|---|---:|",
        f"| 未对齐 | {df['baseline_cs'].mean():.4f} ± {df['baseline_cs'].std():.4f} |",
        f"| 重居中 | {df['aligned_cs'].mean():.4f} ± {df['aligned_cs'].std():.4f} |",
        "",
        f"配对差（重居中 − 未对齐）：{delta.mean():+.4f} ± {df['delta_cs'].std():.4f}；"
        f"{positive} 人提高、{negative} 人降低、{zero} 人不变。",
        f"双侧配对符号翻转置换检验：p = {p_value:.6f}（穷举 512 种符号组合，检验单位为被试）。",
        "",
        "## 次要结果：只换人（`0train`，描述性）",
        "",
        f"- 未对齐：{df['baseline_ss'].mean():.4f} ± {df['baseline_ss'].std():.4f}",
        f"- 重居中：{df['aligned_ss'].mean():.4f} ± {df['aligned_ss'].std():.4f}",
        f"- 配对差：{df['delta_ss'].mean():+.4f} ± {df['delta_ss'].std():.4f}",
        "",
        "## 逐被试结果",
        "",
        "| 被试 | 基线 CS | 重居中 CS | ΔCS | 基线 SS | 重居中 SS | ΔSS |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['subject']} | {row['baseline_cs']:.4f} | {row['aligned_cs']:.4f} | "
            f"{row['delta_cs']:+.4f} | {row['baseline_ss']:.4f} | {row['aligned_ss']:.4f} | "
            f"{row['delta_ss']:+.4f} |"
        )
    lines.extend([
        "",
        "这些结果只描述本次固定干预下的准确率变化，不证明参考点不匹配是原 LOSO 差异的原因，也不单独判定个体差异是否为瓶颈。",
        "",
    ])
    (RES / "v2_recenter_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"\nDone in {time.time() - started_all:.1f}s; "
        f"results: {RES / 'v2_recenter_summary.md'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
