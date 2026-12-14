"""XDS 选 k：在 Wang2025 训练段内部用 5 折 CV 选 CSP 成分数（与 v1 w2_2 同口径）。

主分析训练段 = session "0" 的全部 400 trial（0calibration 240 + 1feedback 160）；
副分析训练段 = session "0" 的 0calibration 240 trial。两者各自选 k，副分析不沿用主分析的 k。
测试段（session "1"）不参与选 k。

输出 results/xds_select_k_subject.csv（--out-dir 可改；sub-01 实测时写到仓库外）。
每次运行整体覆盖该文件（按 --subjects 重算），不与旧文件合并；15 人应一次跑完。
载入与计算分开计时；本脚本不下载（沿用 xds_place_subject 的网络拦截与 fail()）。

用法（在冒烟 venv 里跑，moabb 1.8.0）：
    python scripts/xds_select_k.py --subjects 1-15
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

import xds_place_subject as place  # 复用网络拦截与失败即停

from moabb.datasets import Wang2025
from moabb.paradigms import MotorImagery

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = ROOT / "config" / "channel_order_2a.json"

SEED = 42
GRID = [2, 4, 6, 8]
EVENTS = ["left_hand", "right_hand", "tongue", "feet"]
SESSIONS = ("0", "1")
RUN_TRIALS = {"0calibration": 240, "1feedback": 160}
CAL_RUN = "0calibration"
N_CHANNELS = 22
N_TIMES = 1024
SFREQ = 256.0


def parse_subjects(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def load_contract() -> list[str]:
    """读 2a 通道顺序契约，并核对文件内记录的 sha256（防止手改）。"""
    payload = json.loads(CONTRACT.read_text(encoding="utf-8"))
    names = list(payload["ch_names"])
    digest = hashlib.sha256(
        json.dumps(names, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if digest != payload["ch_names_sha256"]:
        place.fail(None, "channel_order_2a.json 的 ch_names_sha256",
                   payload["ch_names_sha256"], digest)
    if len(names) != N_CHANNELS:
        place.fail(None, "契约通道数", N_CHANNELS, len(names))
    return names


def make_pipeline(n_components: int) -> Pipeline:
    return Pipeline([
        ("csp", CSP(n_components=n_components, reg="ledoit_wolf",
                    log=True, norm_trace=False)),
        ("lda", LDA(solver="lsqr", shrinkage="auto")),
    ])


def select_k(X_train: np.ndarray, y_train: np.ndarray):
    """训练段内部 5 折 CV；并列取较小的 k（dict 插入顺序 2,4,6,8 + max）。"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores: dict[int, float] = {}
    for n_comp in GRID:
        s = cross_val_score(make_pipeline(n_comp), X_train, y_train,
                            cv=cv, scoring="accuracy", n_jobs=1)
        scores[n_comp] = float(s.mean())
    best = max(scores, key=lambda k: scores[k])
    return best, scores


def load_subject(paradigm, ds, subject: int, channels: list[str]):
    """载入一个被试的 epoch，并做通道顺序 / 点数 / 结构断言。"""
    t0 = time.time()
    epochs, y, meta = paradigm.get_data(dataset=ds, subjects=[subject],
                                         return_epochs=True)
    load_s = time.time() - t0

    got = list(epochs.info["ch_names"])
    if got != channels:
        place.fail(subject, "X.info['ch_names'] 与契约逐项相等", channels, got)
    if float(epochs.info["sfreq"]) != SFREQ:
        place.fail(subject, "sfreq", SFREQ, float(epochs.info["sfreq"]))

    data = epochs.get_data()
    del epochs
    if data.shape[1] != N_CHANNELS:
        place.fail(subject, "X.shape[1]", N_CHANNELS, data.shape[1])
    if data.shape[2] != N_TIMES:
        place.fail(subject, "X.shape[2]", N_TIMES, data.shape[2])

    sessions = meta["session"].astype(str).to_numpy()
    runs = meta["run"].astype(str).to_numpy()
    y = np.asarray(y)
    if not (len(data) == len(y) == len(sessions)):
        place.fail(subject, "X / y / meta 长度一致", len(data),
                   f"{len(y)} / {len(sessions)}")
    for sess in SESSIONS:
        for run_key, n_expected in RUN_TRIALS.items():
            n = int(((sessions == sess) & (runs == run_key)).sum())
            if n != n_expected:
                place.fail(subject, f"trial 数 s{sess}/{run_key}", n_expected, n)
    return data, y, sessions, runs, load_s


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

    subjects = parse_subjects(args.subjects)
    ds = Wang2025()
    channels = load_contract()
    paradigm = MotorImagery(n_classes=4, events=EVENTS, fmin=8.0, fmax=30.0,
                            tmin=0.0, tmax=None, channels=channels)

    rows = []
    for s in subjects:
        if s not in ds.subject_list:
            place.fail(s, "被试号在 Wang2025.subject_list 内",
                       f"1-{max(ds.subject_list)}", s)
        data, y, sessions, runs, load_s = load_subject(paradigm, ds, s, channels)

        t1 = time.time()
        tr = sessions == "0"
        best, scores = select_k(data[tr], y[tr])
        compute_main_s = time.time() - t1

        t2 = time.time()
        cal_tr = tr & (runs == CAL_RUN)
        best_cal, scores_cal = select_k(data[cal_tr], y[cal_tr])
        compute_cal_s = time.time() - t2

        row = {
            "subject": s,
            "n_train": int(tr.sum()),
            "n_components": int(best),
            "cv_acc": scores[best],
        }
        for n_comp in GRID:
            row[f"cv_acc_{n_comp}"] = scores[n_comp]
        row["n_train_cal"] = int(cal_tr.sum())
        row["n_components_cal"] = int(best_cal)
        row["cv_acc_cal"] = scores_cal[best_cal]
        for n_comp in GRID:
            row[f"cv_acc_cal_{n_comp}"] = scores_cal[n_comp]
        row["load_s"] = round(load_s, 1)
        row["compute_main_s"] = round(compute_main_s, 1)
        row["compute_cal_s"] = round(compute_cal_s, 1)
        rows.append(row)

        print(
            f"被试 {s}: k={best} (cv {scores[best]:.4f}) | "
            f"cal-only k={best_cal} (cv {scores_cal[best_cal]:.4f}) | "
            f"载入 {row['load_s']}s 计算 {row['compute_main_s']}s + "
            f"{row['compute_cal_s']}s",
            flush=True,
        )
        del data
        gc.collect()

    if place.NETWORK_ATTEMPTS:
        place.fail(None, "零网络请求", 0,
                   f"{len(place.NETWORK_ATTEMPTS)} 次：{place.NETWORK_ATTEMPTS[:3]}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "xds_select_k_subject.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\n结果已写入 {csv_path}")


if __name__ == "__main__":
    main()
