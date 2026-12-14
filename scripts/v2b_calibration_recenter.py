"""V2b: recenter the held-out subject with its own unlabeled 0train calibration session.

Protocol: V2B_PROTOCOL.md. The held-out subject's 1test covariances and labels
never enter the reference-mean estimate.
"""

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
    C_target = {
        s: {session: cov.transform(data[s][session][0]) for session in ("0train", "1test")}
        for s in SUBJECTS
    }

    saved = pd.read_csv(RES / "w4_loso.csv").set_index("subject")
    v2 = pd.read_csv(RES / "v2_recenter_subject.csv").set_index("subject")
    baseline = {}
    max_baseline_difference = 0.0
    for subject in SUBJECTS:
        train = subject_all != subject
        model = make_ts().fit(C_all[train], y_all[train])
        cs = accuracy(model, C_target[subject]["1test"], data[subject]["1test"][1])
        baseline[subject] = cs
        max_baseline_difference = max(
            max_baseline_difference, abs(cs - float(saved.loc[subject, "ts_loso_cs"]))
        )
    if max_baseline_difference > 1e-12:
        raise RuntimeError(
            f"原 LOSO 基线不一致，最大差 {max_baseline_difference:.3g}；停止实验"
        )
    print("原 LOSO 基线逐被试一致，开始 V2b 校准重居中", flush=True)

    C_aligned_all = np.empty_like(C_all)
    for subject in SUBJECTS:
        source = subject_all == subject
        C_aligned_all[source] = recenter(C_all[source])

    rows = []
    for subject in SUBJECTS:
        started = time.time()
        train = subject_all != subject
        model = make_ts().fit(C_aligned_all[train], y_all[train])

        # Calibration reference: held-out subject's 0train only (labels unused).
        reference = mean_covariance(C_target[subject]["0train"], metric="riemann")
        transform = invsqrtm(reference)
        aligned_test = transform @ C_target[subject]["1test"] @ transform.T
        aligned_test = 0.5 * (aligned_test + aligned_test.transpose(0, 2, 1))

        aligned_cs = accuracy(model, aligned_test, data[subject]["1test"][1])
        rows.append({
            "subject": subject,
            "baseline_cs": baseline[subject],
            "v2b_cs": aligned_cs,
            "delta_cs": aligned_cs - baseline[subject],
            "v2_transductive_cs": float(v2.loc[subject, "aligned_cs"]),
            "delta_v2b_minus_v2": aligned_cs - float(v2.loc[subject, "aligned_cs"]),
            "n_target_calibration": len(data[subject]["0train"][1]),
            "n_target_test": len(data[subject]["1test"][1]),
            "runtime_s": round(time.time() - started, 1),
        })
        print(f"被试 {subject} V2b: CS {aligned_cs:.6f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES / "v2b_calibration_subject.csv", index=False)
    delta = df["delta_cs"].to_numpy()
    p_value = paired_sign_flip_p(delta)
    positive = int((delta > 0).sum())
    negative = int((delta < 0).sum())
    zero = int((delta == 0).sum())

    lines = [
        "# V2b 目标被试校准段重居中：LOSO 结果",
        "",
        "本文件按 `V2B_PROTOCOL.md` 的预设方案生成。源被试各自用 `0train` 重居中；"
        "留出被试只用自身 `0train` 的 288 条无标签协方差估计参考均值，再作用于 `1test`。",
        "",
        f"- 原基线逐被试复核：通过；与 `w4_loso.csv` 最大绝对差为 {max_baseline_difference:.3g}",
        "- 留出被试的 `1test` 协方差与标签均未参与参考均值估计或任何选择",
        f"- 总运行时间：{time.time() - started_all:.1f} s",
        "",
        "## 主结果：换人 + 换记录（`1test`）",
        "",
        "| 条件 | 9 被试准确率（均值 ± SD） |",
        "|---|---:|",
        f"| 未对齐 | {df['baseline_cs'].mean():.4f} ± {df['baseline_cs'].std():.4f} |",
        f"| V2b 校准重居中 | {df['v2b_cs'].mean():.4f} ± {df['v2b_cs'].std():.4f} |",
        "",
        f"配对差（V2b − 未对齐）：{delta.mean():+.4f} ± {df['delta_cs'].std():.4f}；"
        f"{positive} 人提高、{negative} 人降低、{zero} 人不变。",
        f"双侧配对符号翻转置换检验：p = {p_value:.6f}（穷举 512 种符号组合，检验单位为被试）。",
        "",
        "## 与直推式 V2 的描述性比较",
        "",
        f"- V2（目标 `1test` 自身参考均值）：{df['v2_transductive_cs'].mean():.4f} ± "
        f"{df['v2_transductive_cs'].std():.4f}",
        f"- V2b（目标 `0train` 校准参考均值）：{df['v2b_cs'].mean():.4f} ± "
        f"{df['v2b_cs'].std():.4f}",
        f"- 逐被试 V2b − V2：{df['delta_v2b_minus_v2'].mean():+.4f} ± "
        f"{df['delta_v2b_minus_v2'].std():.4f}（仅描述，不追加显著性结论）",
        "",
        "## 逐被试结果",
        "",
        "| 被试 | 基线 CS | V2b CS | ΔCS | V2 CS | V2b−V2 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['subject']} | {row['baseline_cs']:.4f} | {row['v2b_cs']:.4f} | "
            f"{row['delta_cs']:+.4f} | {row['v2_transductive_cs']:.4f} | "
            f"{row['delta_v2b_minus_v2']:+.4f} |"
        )
    lines.extend([
        "",
        "V2b 对应“目标被试有无标签校准段”的适应性评估，不代表零校准部署。"
        "即使 V2b 低于 V2，也不能单独证明 V2 的收益来自标签泄漏；即使 V2b 较高，"
        "也不能单独证明个体差异机制或普遍泛化收益。",
        "",
    ])
    (RES / "v2b_calibration_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"\nDone in {time.time() - started_all:.1f}s; "
        f"results: {RES / 'v2b_calibration_summary.md'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
