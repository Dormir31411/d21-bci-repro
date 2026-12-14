"""XDS 跨天评估：Wang2025 上三方法跨 session（session "0" -> session "1"）。

主分析：训练 = session "0" 全部 400 trial，测试 = session "1" 全部 400 trial；
        CSP 的 k 读 xds_select_k_subject.csv 的 n_components，选定后用整个训练段重训，
        测试段只预测一次。
副分析：两侧都只取 0calibration（240 -> 240），k 用 n_components_cal（各自重新选），
        只报描述性，不做检验。
主检验：切空间 - CSP 的逐被试配对差，双侧符号翻转置换，穷举 2^n；只有 n == 15 时才做。

输出（--out-dir，默认 results/）：
    xds_cross_day_subject.csv   主分析逐被试
    xds_cal_only_subject.csv    副分析逐被试（只有 *_cross）
    xds_cross_day_summary.md    汇总 + 环境指纹 + 口径与限制

用法（在冒烟 venv 里跑，moabb 1.8.0）：
    python scripts/xds_cross_day.py --subjects 1-15
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

import xds_place_subject as place  # 复用网络拦截与失败即停
import xds_select_k as selk  # 复用载入、断言与 CSP 管道

from moabb.datasets import Wang2025
from moabb.datasets import download as dl
from moabb.paradigms import MotorImagery

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = ROOT / "config" / "channel_order_2a.json"
REF_2A_CSV = ROOT / "results" / "w3_three_methods.csv"

SEED = selk.SEED
CAL_RUN = selk.CAL_RUN
EVENTS = selk.EVENTS
N_SUBJECTS_PREREGISTERED = 15

READ_FILES: list[Path] = []
_original_data_dl = dl.data_dl


def _tracking_data_dl(*args, **kwargs):
    """记录 moabb 实际读入的本地文件，用于统计本次读入的总字节数。"""
    path = _original_data_dl(*args, **kwargs)
    READ_FILES.append(Path(path))
    return path


def make_ts() -> Pipeline:
    return Pipeline([
        ("ts", TangentSpace(metric="riemann")),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def cv_score(make_model, data, y, n_splits: int = 5) -> float:
    """给定数据内部 5 折，返回各轮准确率均值（与 v1 w3_3 同口径）。"""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    scores = []
    for tr, te in skf.split(data, y):
        model = make_model().fit(data[tr], y[tr])
        scores.append(float((model.predict(data[te]) == y[te]).mean()))
    return float(np.mean(scores))


def sign_flip_p(diffs: np.ndarray) -> tuple[float, int]:
    """双侧符号翻转置换检验，穷举全部 2^n 种符号组合。"""
    n = int(diffs.size)
    obs = float(diffs.mean())
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    means = (signs * diffs).mean(axis=1)
    count = int(np.sum(np.abs(means) >= abs(obs) - 1e-12))
    return count / signs.shape[0], int(signs.shape[0])


def moabb_fingerprint() -> dict:
    """moabb 版本 + 安装来源（源码包 sha256 与 commit），不硬编码。"""
    import importlib.metadata as md

    info = {
        "version": md.version("moabb"),
        "direct_url": None,
        "archive_sha256": None,
        "source_commit": None,
    }
    try:
        text = md.distribution("moabb").read_text("direct_url.json")
        if text:
            payload = json.loads(text)
            info["direct_url"] = payload.get("url")
            hashes = payload.get("archive_info", {}).get("hashes", {})
            info["archive_sha256"] = hashes.get("sha256")
            match = re.search(
                r"moabb-([0-9a-f]{7,40})\.tar\.gz", payload.get("url", "")
            )
            if match:
                info["source_commit"] = match.group(1)
    except Exception:  # noqa: BLE001
        pass
    return info


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt_mean_sd(series: pd.Series) -> str:
    mean = float(series.mean())
    sd = float(series.std())
    if np.isnan(sd):
        return f"{mean:.4f}（标准差未定义，n=1）"
    return f"{mean:.4f} ± {sd:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="1-15", help="被试列表，如 1-15、1,5")
    parser.add_argument("--out-dir", default=str(ROOT / "results"),
                        help="结果目录；sub-01 实测时写到仓库外")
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k_csv = out_dir / "xds_select_k_subject.csv"
    if not k_csv.is_file():
        print(f"ERROR: 找不到选 k 结果 {k_csv}，先跑 scripts/xds_select_k.py",
              file=sys.stderr)
        sys.exit(2)

    k_df = pd.read_csv(k_csv)
    for col in ("subject", "n_components", "n_components_cal", "n_train",
                "n_train_cal"):
        if col not in k_df.columns:
            place.fail(None, f"选 k 文件含列 {col}", True, False)
    k_by_subject = {int(r["subject"]): r for _, r in k_df.iterrows()}
    for s in subjects:
        if s not in k_by_subject:
            place.fail(s, "选 k 文件里有该被试", True, False)
        if int(k_by_subject[s]["n_train"]) != 400:
            place.fail(s, "选 k 的主分析训练量", 400,
                       int(k_by_subject[s]["n_train"]))
        if int(k_by_subject[s]["n_train_cal"]) != 240:
            place.fail(s, "选 k 的副分析训练量", 240,
                       int(k_by_subject[s]["n_train_cal"]))

    ds = Wang2025()
    channels = selk.load_contract()
    paradigm = MotorImagery(n_classes=4, events=EVENTS, fmin=8.0, fmax=30.0,
                            tmin=0.0, tmax=None, channels=channels)

    dl.data_dl = _tracking_data_dl

    rows: list[dict] = []
    cal_rows: list[dict] = []
    for s in subjects:
        if s not in ds.subject_list:
            place.fail(s, "被试号在 Wang2025.subject_list 内",
                       f"1-{max(ds.subject_list)}", s)
        k = int(k_by_subject[s]["n_components"])
        k_cal = int(k_by_subject[s]["n_components_cal"])

        data, y, sessions, runs, load_s = selk.load_subject(paradigm, ds, s,
                                                            channels)
        tr = sessions == "0"
        te = sessions == "1"

        t1 = time.time()
        X_tr, y_tr = data[tr], y[tr]
        X_te, y_te = data[te], y[te]
        cov = Covariances(estimator="lwf")
        C_tr = cov.fit_transform(X_tr)
        C_te = cov.transform(X_te)

        csp_cross = float(
            (selk.make_pipeline(k).fit(X_tr, y_tr).predict(X_te) == y_te).mean()
        )
        csp_cv = cv_score(lambda: selk.make_pipeline(k), X_te, y_te)
        mdm_cross = float(
            (MDM(metric="riemann").fit(C_tr, y_tr).predict(C_te) == y_te).mean()
        )
        mdm_cv = cv_score(lambda: MDM(metric="riemann"), C_te, y_te)
        ts_cross = float(
            (make_ts().fit(C_tr, y_tr).predict(C_te) == y_te).mean()
        )
        ts_cv = cv_score(make_ts, C_te, y_te)
        compute_main_s = time.time() - t1

        t2 = time.time()
        cal = runs == CAL_RUN
        ctr = tr & cal
        cte = te & cal
        Xc_tr, yc_tr = data[ctr], y[ctr]
        Xc_te, yc_te = data[cte], y[cte]
        cov_cal = Covariances(estimator="lwf")
        Cc_tr = cov_cal.fit_transform(Xc_tr)
        Cc_te = cov_cal.transform(Xc_te)
        csp_cross_cal = float(
            (selk.make_pipeline(k_cal).fit(Xc_tr, yc_tr).predict(Xc_te)
             == yc_te).mean()
        )
        mdm_cross_cal = float(
            (MDM(metric="riemann").fit(Cc_tr, yc_tr).predict(Cc_te)
             == yc_te).mean()
        )
        ts_cross_cal = float(
            (make_ts().fit(Cc_tr, yc_tr).predict(Cc_te) == yc_te).mean()
        )
        compute_cal_s = time.time() - t2

        rows.append({
            "subject": s,
            "n_comp": k,
            "n_train": int(tr.sum()),
            "n_test": int(te.sum()),
            "csp_cross": csp_cross,
            "csp_cv": csp_cv,
            "csp_gap": csp_cv - csp_cross,
            "mdm_cross": mdm_cross,
            "mdm_cv": mdm_cv,
            "mdm_gap": mdm_cv - mdm_cross,
            "ts_cross": ts_cross,
            "ts_cv": ts_cv,
            "ts_gap": ts_cv - ts_cross,
            "load_s": round(load_s, 1),
            "compute_main_s": round(compute_main_s, 1),
            "compute_cal_s": round(compute_cal_s, 1),
        })
        cal_rows.append({
            "subject": s,
            "n_comp_cal": k_cal,
            "n_train_cal": int(ctr.sum()),
            "n_test_cal": int(cte.sum()),
            "csp_cross": csp_cross_cal,
            "mdm_cross": mdm_cross_cal,
            "ts_cross": ts_cross_cal,
            "load_s": round(load_s, 1),
            "compute_cal_s": round(compute_cal_s, 1),
        })

        r = rows[-1]
        print(
            f"被试 {s}: CSP {r['csp_cross']:.3f}/{r['csp_cv']:.3f}  "
            f"MDM {r['mdm_cross']:.3f}/{r['mdm_cv']:.3f}  "
            f"TS {r['ts_cross']:.3f}/{r['ts_cv']:.3f}  "
            f"cal-only CSP {csp_cross_cal:.3f} MDM {mdm_cross_cal:.3f} "
            f"TS {ts_cross_cal:.3f}  (载入 {r['load_s']}s 计算 "
            f"{r['compute_main_s']}s + {r['compute_cal_s']}s)",
            flush=True,
        )
        del data
        gc.collect()

    dl.data_dl = _original_data_dl

    if place.NETWORK_ATTEMPTS:
        place.fail(None, "零网络请求", 0,
                   f"{len(place.NETWORK_ATTEMPTS)} 次：{place.NETWORK_ATTEMPTS[:3]}")

    df = pd.DataFrame(rows)
    cal_df = pd.DataFrame(cal_rows)
    df.to_csv(out_dir / "xds_cross_day_subject.csv", index=False)
    cal_df.to_csv(out_dir / "xds_cal_only_subject.csv", index=False)

    n = len(df)
    diffs = (df["ts_cross"] - df["csp_cross"]).to_numpy()
    if n == N_SUBJECTS_PREREGISTERED:
        p_val, n_perm = sign_flip_p(diffs)
        n_pos = int((diffs > 0).sum())
        test_block = (
            f"- 逐被试差（切空间 − CSP）：{', '.join(f'{d:+.4f}' for d in diffs)}\n"
            f"- 组均值：{float(diffs.mean()):+.4f}；切空间高于 CSP 的被试数："
            f"{n_pos}/{n}\n"
            f"- 双侧符号翻转置换检验（穷举 {n_perm} 种符号组合）：p = {p_val:.4f}\n"
        )
        banner = ""
    else:
        test_block = (
            f"- 未做：预注册口径要求 {N_SUBJECTS_PREREGISTERED} 名被试，"
            f"本次 n = {n}。\n"
        )
        banner = (
            "> 本文件不是预注册的主结果：n = " + str(n) + " ≠ "
            + str(N_SUBJECTS_PREREGISTERED) + "，主检验未做。\n\n"
        )

    if REF_2A_CSV.is_file():
        ref = pd.read_csv(REF_2A_CSV)
        ref_means = {
            "csp": float(ref["csp_cross"].mean()),
            "mdm": float(ref["mdm_cross"].mean()),
            "ts": float(ref["ts_cross"].mean()),
        }
        cur_means = {
            "csp": float(df["csp_cross"].mean()),
            "mdm": float(df["mdm_cross"].mean()),
            "ts": float(df["ts_cross"].mean()),
        }
        lines = [
            "- 2a（results/w3_three_methods.csv 重算）："
            f"CSP {ref_means['csp']:.4f} / MDM {ref_means['mdm']:.4f} / "
            f"切空间 {ref_means['ts']:.4f}",
            f"- Wang2025（本表）：CSP {cur_means['csp']:.4f} / "
            f"MDM {cur_means['mdm']:.4f} / 切空间 {cur_means['ts']:.4f}",
            "",
            "| 配对 | 2a 差 | Wang2025 差 | 方向 |",
            "|---|---|---|---|",
        ]
        for a, b, na, nb in (("ts", "csp", "切空间", "CSP"),
                             ("ts", "mdm", "切空间", "MDM"),
                             ("csp", "mdm", "CSP", "MDM")):
            d_ref = ref_means[a] - ref_means[b]
            d_cur = cur_means[a] - cur_means[b]
            if d_ref == 0 or d_cur == 0:
                direction = "无法判方向"
            elif (d_ref > 0) == (d_cur > 0):
                direction = "一致"
            else:
                direction = "不一致"
            lines.append(
                f"| {na} − {nb} | {d_ref:+.4f} | {d_cur:+.4f} | {direction} |"
            )
        ref_block = "\n".join(lines)
    else:
        ref_block = f"- 未找到 {REF_2A_CSV.as_posix()}，未做排序对照。"

    fp = moabb_fingerprint()
    import mne
    import pyriemann
    import scipy
    import sklearn

    total_bytes = int(sum(p.stat().st_size for p in READ_FILES))
    summary = f"""# 跨数据集核验：Wang2025 上三方法跨 session 结果

生成：{date.today().isoformat()}；被试：{subjects}（n = {n}）
脚本：scripts/xds_cross_day.py；选 k 文件：{k_csv.as_posix()}

{banner}## 环境指纹

| 项 | 值 |
|---|---|
| Python | {sys.version.split()[0]} |
| moabb | {fp['version']}（源码包 commit {fp['source_commit']}，sha256 {fp['archive_sha256']}） |
| mne | {mne.__version__} |
| numpy / pandas / scikit-learn / pyriemann / scipy | {np.__version__} / {pd.__version__} / {sklearn.__version__} / {pyriemann.__version__} / {scipy.__version__} |
| config/channel_order_2a.json sha256 | {file_sha256(CONTRACT)} |
| 选 k 文件 sha256 | {file_sha256(k_csv)} |
| 本次读入的数据文件 | {len(READ_FILES)} 个，共 {total_bytes:,} 字节 |
| MNE_DATASETS_WANG2025_PATH | {Path(mirror_env).as_posix()} |
| 网络请求 | {len(place.NETWORK_ATTEMPTS)} 次（脚本内拦截） |

## 主分析（session "0" 400 trial → session "1" 400 trial）

| 方法 | 跨天准确率 | session "1" 内 5 折 | gap |
|---|---|---|---|
| CSP+LDA | {fmt_mean_sd(df['csp_cross'])} | {fmt_mean_sd(df['csp_cv'])} | {fmt_mean_sd(df['csp_gap'])} |
| MDM | {fmt_mean_sd(df['mdm_cross'])} | {fmt_mean_sd(df['mdm_cv'])} | {fmt_mean_sd(df['mdm_gap'])} |
| 切空间+LR | {fmt_mean_sd(df['ts_cross'])} | {fmt_mean_sd(df['ts_cv'])} | {fmt_mean_sd(df['ts_gap'])} |

逐被试见 xds_cross_day_subject.csv。session "1" 内 5 折与 gap 只作描述性。

## 主检验（预注册：切空间 − CSP）

{test_block}
## 副分析（两侧只取 0calibration，240 → 240）

| 方法 | 跨天准确率 |
|---|---|
| CSP+LDA | {fmt_mean_sd(cal_df['csp_cross'])} |
| MDM | {fmt_mean_sd(cal_df['mdm_cross'])} |
| 切空间+LR | {fmt_mean_sd(cal_df['ts_cross'])} |

只报描述性，不做显著性检验；逐被试见 xds_cal_only_subject.csv。

## 排序对照（只比方向，不比绝对值）

{ref_block}

## 口径与限制（与 CROSS_DATASET_PROTOCOL.md 同源）

- 绝对值不可比：训练量 288（2a 每 session）vs 400（Wang2025 每 session）；每天 run 结构不同；采样率与点数 250 Hz / 1001 vs 256 Hz / 1024；通道来源不同（按名称从 62 里选 22，montage 为 colin27_1005）；依赖栈不同（moabb 1.7.2 vs {fp['version']}）。
- 越界预警：即使主对比在 Wang2025 上显著，也只能写「在 Wang2025 上观察到切空间高于 CSP，方向与 2a 一致」；2a 上这一对本身 p ≈ 0.18 未达显著，不能写「复现 / 证明」。
- fb 段：fb 段是否含反馈呈现带来的额外成分未核，cal→fb 的差值不能全部归因于「在线段更难」；副分析（两侧 cal-only）用于检验这一点。
- gap 的额外混杂：session "1" 内 CV 参考值与 gap 额外包含 cal+fb 混合与训练量差异，只能作描述性。
- 未做但已声明：B（2a 训练的模型迁移到 Wang2025）未做。
"""

    summary_path = out_dir / "xds_cross_day_summary.md"
    summary_path.write_text(summary, encoding="utf-8")

    print()
    print("=" * 74)
    print(f"汇总（n = {n}）")
    print("=" * 74)
    for name, key in (("CSP+LDA", "csp"), ("MDM", "mdm"), ("切空间+LR", "ts")):
        print(f"{name:<12} 跨天 {fmt_mean_sd(df[key + '_cross'])}  "
              f"session 内 {fmt_mean_sd(df[key + '_cv'])}  "
              f"gap {fmt_mean_sd(df[key + '_gap'])}")
    print()
    print(f"结果已写入 {out_dir.as_posix()}")


if __name__ == "__main__":
    main()
