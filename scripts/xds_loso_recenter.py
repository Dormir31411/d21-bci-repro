"""XDS LOSO 重居中：在 Wang2025 上检验 v2b 的干预效应方向是否与 2a 一致。

协议：XDS_LOSO_PROTOCOL.md（2026-12-18 预注册，提交 72ae808）。本脚本晚于协议编写，
不根据结果追加模型、参考点变体或重复次数。

主分析：其余 14 名被试的 session "0"（400 条）训练 → 留出被试的 session "1"（400 条）测试。
    baseline  未对齐切空间 + LR；参考点由训练集估计，留出被试不做任何变换。
    v2b       源被试各自用自身 session "0" 的全部无标签协方差重居中；留出被试只用自身
              session "0" 的 400 条无标签协方差估计 R_cal，A_cal = R_cal^(-1/2)，
              把 A_cal C A_cal^T 用于其 session "1" 预测。
    v2        训练侧同上；留出被试的参考均值改由其 session "1" 全部无标签协方差估计
              （直推式），只作描述性。
主检验：15 名被试 v2b − baseline 的逐被试配对差，双侧符号翻转置换，穷举 2^15 = 32768。
副分析：两侧都只取 0calibration（240 → 240），只报描述性，不做检验。

预检 A：本次协方差重算同人跨天切空间准确率，与 results/xds_cross_day_subject.csv 的
        ts_cross 逐被试比对（容差 1e-12），不一致即停且不写任何新结果文件。
预检 B：LOSO 基线走两条独立路径互校——路径 A 用 Pipeline([TangentSpace, LR])，
        路径 B 显式用 mean_covariance 求参考点、tangent_space 投影、单独拟合 LR。

输出（--out-dir，默认 results/）：
    xds_loso_subject.csv    逐被试（主分析 + 副分析 + 两项预检）
    xds_loso_summary.md     汇总 + 环境指纹 + 口径与限制

用法（在 xds venv 里跑，moabb 1.8.0）：
    python scripts/xds_loso_recenter.py --subjects 1-15
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata as md
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from pyriemann.estimation import Covariances
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import mean_covariance
from pyriemann.tangentspace import tangent_space

import xds_place_subject as place  # 先装网络拦截；复用失败即停
import xds_select_k as selk  # 复用载入、断言与通道契约
import xds_cross_day as cross  # 复用 make_ts / sign_flip_p / 读入字节统计
import v2b_calibration_recenter as v2b  # 复用 2a 的 recenter 定义，不复制

from moabb.datasets import Wang2025
from moabb.datasets import download as dl
from moabb.paradigms import MotorImagery

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = ROOT / "config" / "channel_order_2a.json"
REF_CROSS_DAY_CSV = ROOT / "results" / "xds_cross_day_subject.csv"

SEED = selk.SEED
CAL_RUN = selk.CAL_RUN
EVENTS = selk.EVENTS
N_SUBJECTS_PREREGISTERED = 15
N_PER_SUBJECT = 400  # 主分析：每被试每 session 240 cal + 160 fb
N_PER_SUBJECT_CAL = 240  # 副分析：两侧都只取 0calibration
N_CHANNELS = selk.N_CHANNELS
TOL = 1e-12


def recenter_with_reference(covariances: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """用外部给定的参考点重居中；写法与 v2b_calibration_recenter.py 的留出被试分支一致。"""
    transform = invsqrtm(reference)
    aligned = transform @ covariances @ transform.T
    return 0.5 * (aligned + aligned.transpose(0, 2, 1))


def accuracy(model, covariances: np.ndarray, labels: np.ndarray) -> float:
    return float((model.predict(covariances) == labels).mean())


def load_reference_ts_cross() -> dict[int, float]:
    """预检 A 的锚点：2026-12-11 那次跨天核验的逐被试 ts_cross。"""
    if not REF_CROSS_DAY_CSV.is_file():
        place.fail(None, f"预检 A 锚点文件存在 {REF_CROSS_DAY_CSV.as_posix()}", True, False)
    ref = pd.read_csv(REF_CROSS_DAY_CSV)
    if "ts_cross" not in ref.columns or "subject" not in ref.columns:
        place.fail(None, "锚点文件含 subject 与 ts_cross 列", True,
                   list(ref.columns))
    return {int(r["subject"]): float(r["ts_cross"]) for _, r in ref.iterrows()}


def load_all(subjects: list[int], ds, paradigm, channels: list[str],
             ref_ts: dict[int, float]) -> dict[int, dict]:
    """逐被试载入 → 协方差 → 预检 A；算完即释放 epoch，不缓存 X。"""
    store: dict[int, dict] = {}
    for s in subjects:
        if s not in ds.subject_list:
            place.fail(s, "被试号在 Wang2025.subject_list 内",
                       f"1-{max(ds.subject_list)}", s)
        data, y, sessions, runs, load_s = selk.load_subject(paradigm, ds, s, channels)

        tr = sessions == "0"
        te = sessions == "1"
        cal = runs == CAL_RUN
        ctr = tr & cal
        cte = te & cal

        cov = Covariances(estimator="lwf")
        C_tr = cov.fit_transform(data[tr])
        C_te = cov.transform(data[te])
        cov_cal = Covariances(estimator="lwf")
        Cc_tr = cov_cal.fit_transform(data[ctr])
        Cc_te = cov_cal.transform(data[cte])

        y_tr = np.asarray(y[tr])
        y_te = np.asarray(y[te])
        yc_tr = np.asarray(y[ctr])
        yc_te = np.asarray(y[cte])

        # 预检 A：与 xds_cross_day.py 同一条管线、同一写法重算同人跨天准确率。
        ts_cross = accuracy(cross.make_ts().fit(C_tr, y_tr), C_te, y_te)
        ref = ref_ts[s]
        diff = abs(ts_cross - ref)
        if diff > TOL:
            place.fail(s, "预检 A：本次重算的 ts_cross 与锚点 CSV 一致", ref, ts_cross)

        # 源被试的重居中只依赖自身 session "0"，与留出谁无关，故一次算好。
        store[s] = {
            "C_s0": C_tr,
            "y_s0": y_tr,
            "C_s1": C_te,
            "y_s1": y_te,
            "C_s0_cal": Cc_tr,
            "y_s0_cal": yc_tr,
            "C_s1_cal": Cc_te,
            "y_s1_cal": yc_te,
            "C_s0_aligned": v2b.recenter(C_tr),
            "C_s0_cal_aligned": v2b.recenter(Cc_tr),
            "precheck_a_ts_cross": ts_cross,
            "precheck_a_ref": ref,
            "precheck_a_abs_diff": diff,
            "load_s": round(load_s, 1),
        }
        print(
            f"被试 {s}: 载入 {load_s:.1f}s；预检 A ts_cross {ts_cross:.6f} "
            f"（锚点 {ref:.6f}，差 {diff:.2e}）",
            flush=True,
        )
        del data, y, sessions, runs, cov, cov_cal
        gc.collect()
    return store


def fold_arrays(store: dict[int, dict], subjects: list[int], held_out: int,
                cal_only: bool):
    """拼出某一折的训练 / 测试协方差与标签，并做逐折断言。"""
    k_tr = "C_s0_cal" if cal_only else "C_s0"
    k_te = "C_s1_cal" if cal_only else "C_s1"
    ky_tr = "y_s0_cal" if cal_only else "y_s0"
    ky_te = "y_s1_cal" if cal_only else "y_s1"
    k_al = "C_s0_cal_aligned" if cal_only else "C_s0_aligned"
    n_per = N_PER_SUBJECT_CAL if cal_only else N_PER_SUBJECT
    label = "副分析" if cal_only else "主分析"

    sources = [s for s in subjects if s != held_out]
    if len(sources) != len(subjects) - 1:
        place.fail(held_out, f"{label}：源被试数", len(subjects) - 1, len(sources))

    train_C = np.concatenate([store[s][k_tr] for s in sources])
    train_y = np.concatenate([store[s][ky_tr] for s in sources])
    train_subj = np.concatenate(
        [np.full(len(store[s][k_tr]), s) for s in sources]
    )
    train_C_aligned = np.concatenate([store[s][k_al] for s in sources])

    test_C = store[held_out][k_te]
    test_y = store[held_out][ky_te]
    cal_C = store[held_out][k_tr]

    n_train_expected = (len(subjects) - 1) * n_per
    if train_C.shape != (n_train_expected, N_CHANNELS, N_CHANNELS):
        place.fail(held_out, f"{label}：训练集形状",
                   (n_train_expected, N_CHANNELS, N_CHANNELS), train_C.shape)
    n_held = int((train_subj == held_out).sum())
    if n_held != 0:
        place.fail(held_out, f"{label}：训练集不含留出被试的试次", 0, n_held)
    if len(train_y) != n_train_expected:
        place.fail(held_out, f"{label}：训练标签数", n_train_expected, len(train_y))
    if test_C.shape != (n_per, N_CHANNELS, N_CHANNELS):
        place.fail(held_out, f"{label}：测试集形状",
                   (n_per, N_CHANNELS, N_CHANNELS), test_C.shape)
    if len(test_y) != n_per:
        place.fail(held_out, f"{label}：测试标签数", n_per, len(test_y))
    if cal_C.shape != (n_per, N_CHANNELS, N_CHANNELS):
        place.fail(held_out, f"{label}：留出被试校准段形状",
                   (n_per, N_CHANNELS, N_CHANNELS), cal_C.shape)
    if not np.shares_memory(cal_C, store[held_out][k_tr]):
        place.fail(held_out, f"{label}：校准段取自留出被试 session \"0\"", True, False)

    return train_C, train_y, train_C_aligned, test_C, test_y, cal_C


def run_fold(store: dict[int, dict], subjects: list[int], held_out: int,
             cal_only: bool) -> dict:
    """跑一折的 baseline / v2b / v2；主分析另跑预检 B 的路径 B。"""
    (train_C, train_y, train_C_aligned,
     test_C, test_y, cal_C) = fold_arrays(store, subjects, held_out, cal_only)

    base_model = cross.make_ts().fit(train_C, train_y)
    acc_base = accuracy(base_model, test_C, test_y)

    al_model = cross.make_ts().fit(train_C_aligned, train_y)

    # v2b：参考均值只用留出被试 session "0" 的无标签协方差。
    r_cal = mean_covariance(cal_C, metric="riemann")
    acc_v2b = accuracy(al_model, recenter_with_reference(test_C, r_cal), test_y)

    # v2：直推式，参考均值用留出被试 session "1" 的无标签协方差（标签同样不参与）。
    r_test = mean_covariance(test_C, metric="riemann")
    acc_v2 = accuracy(al_model, recenter_with_reference(test_C, r_test), test_y)

    out = {
        "baseline": acc_base,
        "v2b": acc_v2b,
        "v2": acc_v2,
    }

    if not cal_only:
        # 预检 B 路径 B：不经 TangentSpace 估计器，显式求参考点并投影。
        ref = mean_covariance(train_C, metric="riemann")
        ts_train = tangent_space(train_C, ref, metric="riemann")
        ts_test = tangent_space(test_C, ref, metric="riemann")
        lr = LogisticRegression(max_iter=2000, random_state=SEED).fit(ts_train, train_y)
        acc_b = float((lr.predict(ts_test) == test_y).mean())
        diff_b = abs(acc_b - acc_base)
        if diff_b > TOL:
            place.fail(held_out, "预检 B：两条独立路径的基线准确率一致",
                       acc_base, acc_b)
        out["precheck_b_path_a"] = acc_base
        out["precheck_b_path_b"] = acc_b
        out["precheck_b_abs_diff"] = diff_b

    return out


def fmt_mean_sd(series: pd.Series) -> str:
    return f"{float(series.mean()):.4f} ± {float(series.std()):.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="1-15", help="被试列表，如 1-15、1,2")
    parser.add_argument("--out-dir", default=str(ROOT / "results"),
                        help="结果目录；冒烟实测时写到仓库外")
    parser.add_argument("--mirror-root", default=None,
                        help="MNE_DATASETS_WANG2025_PATH；不给则读环境变量")
    args = parser.parse_args()

    if args.mirror_root is not None:
        os.environ["MNE_DATASETS_WANG2025_PATH"] = str(Path(args.mirror_root))
    mirror_env = os.environ.get("MNE_DATASETS_WANG2025_PATH")
    if not mirror_env:
        print("ERROR: 未设置 MNE_DATASETS_WANG2025_PATH，也未给 --mirror-root",
              file=sys.stderr)
        sys.exit(2)
    Path(mirror_env).mkdir(parents=True, exist_ok=True)

    subjects = selk.parse_subjects(args.subjects)
    if len(subjects) < 2:
        print("ERROR: LOSO 至少需要 2 名被试（1 名无法构成训练集）", file=sys.stderr)
        sys.exit(2)
    ref_ts = load_reference_ts_cross()
    for s in subjects:
        if s not in ref_ts:
            place.fail(s, "锚点 CSV 里有该被试", True, False)

    ds = Wang2025()
    channels = selk.load_contract()
    paradigm = MotorImagery(n_classes=4, events=EVENTS, fmin=8.0, fmax=30.0,
                            tmin=0.0, tmax=None, channels=channels)

    dl.data_dl = cross._tracking_data_dl
    started_all = time.time()

    store = load_all(subjects, ds, paradigm, channels, ref_ts)

    rows: list[dict] = []
    for s in subjects:
        t0 = time.time()
        main_res = run_fold(store, subjects, s, cal_only=False)
        cal_res = run_fold(store, subjects, s, cal_only=True)
        fold_s = round(time.time() - t0, 1)
        rows.append({
            "subject": s,
            "n_train": (len(subjects) - 1) * N_PER_SUBJECT,
            "n_test": N_PER_SUBJECT,
            "n_train_cal": (len(subjects) - 1) * N_PER_SUBJECT_CAL,
            "n_test_cal": N_PER_SUBJECT_CAL,
            "baseline_acc": main_res["baseline"],
            "v2b_acc": main_res["v2b"],
            "v2_acc": main_res["v2"],
            "delta_v2b_minus_baseline": main_res["v2b"] - main_res["baseline"],
            "delta_v2b_minus_v2": main_res["v2b"] - main_res["v2"],
            "delta_v2_minus_baseline": main_res["v2"] - main_res["baseline"],
            "baseline_acc_cal": cal_res["baseline"],
            "v2b_acc_cal": cal_res["v2b"],
            "v2_acc_cal": cal_res["v2"],
            "delta_v2b_minus_baseline_cal": cal_res["v2b"] - cal_res["baseline"],
            "delta_v2b_minus_v2_cal": cal_res["v2b"] - cal_res["v2"],
            "delta_v2_minus_baseline_cal": cal_res["v2"] - cal_res["baseline"],
            "precheck_a_ts_cross": store[s]["precheck_a_ts_cross"],
            "precheck_a_ref_ts_cross": store[s]["precheck_a_ref"],
            "precheck_a_abs_diff": store[s]["precheck_a_abs_diff"],
            "precheck_b_path_a": main_res["precheck_b_path_a"],
            "precheck_b_path_b": main_res["precheck_b_path_b"],
            "precheck_b_abs_diff": main_res["precheck_b_abs_diff"],
            "load_s": store[s]["load_s"],
            "fold_s": fold_s,
        })
        r = rows[-1]
        print(
            f"被试 {s}: 基线 {r['baseline_acc']:.4f}  v2b {r['v2b_acc']:.4f}  "
            f"v2 {r['v2_acc']:.4f}  Δ(v2b−基线) {r['delta_v2b_minus_baseline']:+.4f}  "
            f"| cal-only 基线 {r['baseline_acc_cal']:.4f} v2b {r['v2b_acc_cal']:.4f} "
            f"v2 {r['v2_acc_cal']:.4f}  ({fold_s}s)",
            flush=True,
        )

    dl.data_dl = cross._original_data_dl

    if place.NETWORK_ATTEMPTS:
        place.fail(None, "零网络请求", 0,
                   f"{len(place.NETWORK_ATTEMPTS)} 次：{place.NETWORK_ATTEMPTS[:3]}")

    total_s = time.time() - started_all

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "xds_loso_subject.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # 汇总数字一律从落盘的 CSV 重读后计算，不沿用内存里的行。
    df = pd.read_csv(csv_path)
    n = len(df)
    diffs = df["delta_v2b_minus_baseline"].to_numpy()
    n_pos = int((diffs > 0).sum())
    n_neg = int((diffs < 0).sum())
    n_zero = int((diffs == 0).sum())

    if n == N_SUBJECTS_PREREGISTERED:
        p_val, n_perm = cross.sign_flip_p(diffs)
        test_block = (
            f"- 逐被试差（v2b − 基线）：{', '.join(f'{d:+.4f}' for d in diffs)}\n"
            f"- 组均值：{float(diffs.mean()):+.4f} ± {float(df['delta_v2b_minus_baseline'].std()):.4f}；"
            f"提高 {n_pos} 人、降低 {n_neg} 人、不变 {n_zero} 人（共 {n} 人）\n"
            f"- 双侧符号翻转置换检验（穷举 {n_perm} 种符号组合，含观测本身）："
            f"p = {p_val:.6f}\n"
        )
        banner = ""
    else:
        p_val, n_perm = None, None
        test_block = (
            f"- 未做：预注册口径要求 {N_SUBJECTS_PREREGISTERED} 名被试，本次 n = {n}。\n"
        )
        banner = (
            "> 本文件不是预注册的主结果：n = " + str(n) + " ≠ "
            + str(N_SUBJECTS_PREREGISTERED) + "，主检验未做。\n\n"
        )

    fp = cross.moabb_fingerprint()
    import mne
    import pyriemann
    import scipy
    import sklearn

    read_files = list(cross.READ_FILES)
    total_bytes = int(sum(p.stat().st_size for p in read_files))
    try:
        hf_version = md.version("huggingface_hub")
    except Exception:  # noqa: BLE001
        hf_version = "未安装"

    subject_lines = []
    for _, r in df.iterrows():
        subject_lines.append(
            f"| {int(r['subject'])} | {r['baseline_acc']:.4f} | {r['v2b_acc']:.4f} | "
            f"{r['v2_acc']:.4f} | {r['delta_v2b_minus_baseline']:+.4f} | "
            f"{r['delta_v2b_minus_v2']:+.4f} | {r['delta_v2_minus_baseline']:+.4f} |"
        )
    subject_table = "\n".join(subject_lines)

    summary = f"""# Wang2025 留一被试（LOSO）重居中：v2b 与未对齐基线

生成：{date.today().isoformat()}；被试：{subjects}（n = {n}）
脚本：scripts/xds_loso_recenter.py；协议：XDS_LOSO_PROTOCOL.md；逐被试：xds_loso_subject.csv

{banner}## 环境指纹

| 项 | 值 |
|---|---|
| Python | {sys.version.split()[0]} |
| moabb | {fp['version']}（源码包 commit {fp['source_commit']}，sha256 {fp['archive_sha256']}） |
| mne | {mne.__version__} |
| numpy / pandas / scikit-learn / pyriemann / scipy | {np.__version__} / {pd.__version__} / {sklearn.__version__} / {pyriemann.__version__} / {scipy.__version__} |
| huggingface_hub | {hf_version} |
| config/channel_order_2a.json sha256 | {cross.file_sha256(CONTRACT)} |
| 本次读入的数据文件 | {len(read_files)} 个，共 {total_bytes:,} 字节 |
| MNE_DATASETS_WANG2025_PATH | {Path(mirror_env).as_posix()} |
| 网络请求 | {len(place.NETWORK_ATTEMPTS)} 次（脚本内拦截） |

## 预检

- 预检 A（本次重算的同人跨天切空间准确率对 results/xds_cross_day_subject.csv 的 ts_cross）：
  {n} 名被试全部通过，最大绝对差 {float(df['precheck_a_abs_diff'].max()):.3g}（容差 1e-12）。
- 预检 B（LOSO 基线的两条独立路径：Pipeline([TangentSpace, LR]) 对显式
  mean_covariance + tangent_space + LR）：{n} 名被试全部通过，最大绝对差
  {float(df['precheck_b_abs_diff'].max()):.3g}（容差 1e-12）。
- 逐折断言：训练集不含留出被试任何试次、留出被试标签不参与任何变换与参考均值，
  {2 * n} 折（主分析 {n} + 副分析 {n}）全部通过。

## 主分析（14 人 session "0" 的 400 条 → 留出者 session "1" 的 400 条）

| 条件 | 准确率（均值 ± SD） |
|---|---:|
| 未对齐基线 | {fmt_mean_sd(df['baseline_acc'])} |
| v2b（留出者自身 session "0" 无标签校准） | {fmt_mean_sd(df['v2b_acc'])} |
| v2（直推式，留出者 session "1" 无标签） | {fmt_mean_sd(df['v2_acc'])} |

## 主检验（预注册：v2b − 未对齐基线）

{test_block}
## 描述性比较（不追加第二个显著性结论）

- v2b − v2：{float(df['delta_v2b_minus_v2'].mean()):+.4f} ± {float(df['delta_v2b_minus_v2'].std()):.4f}
- v2 − 基线：{float(df['delta_v2_minus_baseline'].mean()):+.4f} ± {float(df['delta_v2_minus_baseline'].std()):.4f}

## 副分析（两侧都只取 0calibration，240 → 240；只报描述性）

| 条件 | 准确率（均值 ± SD） |
|---|---:|
| 未对齐基线 | {fmt_mean_sd(df['baseline_acc_cal'])} |
| v2b | {fmt_mean_sd(df['v2b_acc_cal'])} |
| v2 | {fmt_mean_sd(df['v2_acc_cal'])} |

- v2b − 基线（cal-only）：{float(df['delta_v2b_minus_baseline_cal'].mean()):+.4f} ± {float(df['delta_v2b_minus_baseline_cal'].std()):.4f}

## 逐被试（主分析）

| 被试 | 基线 | v2b | v2 | v2b−基线 | v2b−v2 | v2−基线 |
|---:|---:|---:|---:|---:|---:|---:|
{subject_table}

## 口径与限制（与 XDS_LOSO_PROTOCOL.md 的预设限制句同源）

- 训练量差 2.4 倍：2a 的 LOSO 训练量是 8×288 = 2304 条，Wang2025 主分析是 14×400 = 5600 条（副分析 14×240 = 3360 条）。两边的配对差不能当作同一条件下的重复。
- 其余不可比项沿用 CROSS_DATASET_PROTOCOL.md：采样率与点数 250 Hz / 1001 对 256 Hz / 1024；通道来源不同（2a 是设备原始 22 通道，Wang2025 是从 62 里按名称选，montage 为 colin27_1005）；依赖栈不同（moabb 1.7.2 对 {fp['version']}）；每天 run 结构不同。
- v2b 是「目标被试有无标签校准段」的适应性评估，v2 是用到目标 session 无标签协方差的直推式评估，两者都不代表零校准部署。v2b 低于 v2 不能单独证明 v2 的收益来自测试分布信息；v2b 高于基线也不能单独证明个体差异机制或普遍泛化收益。
- 越界预警：即使主检验在 Wang2025 上显著，也只能写「在 Wang2025 上观察到 v2b 高于未对齐基线，方向与 2a 一致」；2a 上这一条本身是单一数据集上的固定干预结果，不能写「复现 / 证明」。
- 本次总运行时间：{total_s:.1f} s（载入 {sum(store[s]['load_s'] for s in subjects):.1f} s）。
"""

    summary_path = out_dir / "xds_loso_summary.md"
    summary_path.write_text(summary, encoding="utf-8")

    print()
    print("=" * 74)
    print(f"汇总（n = {n}）")
    print("=" * 74)
    print(f"基线 {fmt_mean_sd(df['baseline_acc'])}  "
          f"v2b {fmt_mean_sd(df['v2b_acc'])}  v2 {fmt_mean_sd(df['v2_acc'])}")
    print(f"v2b − 基线：{float(diffs.mean()):+.4f}；提高 {n_pos} / 降低 {n_neg} / "
          f"不变 {n_zero}")
    if p_val is not None:
        print(f"双侧符号翻转置换 p = {p_val:.6f}（穷举 {n_perm}）")
    print(f"结果已写入 {out_dir.as_posix()}")


if __name__ == "__main__":
    main()
