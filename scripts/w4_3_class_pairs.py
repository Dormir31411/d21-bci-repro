r"""
W4-3  六类别对二分类复核：feet–tongue 是否仍低于其余五对

协议：W4_3_PROTOCOL.md（预注册；commit eeba57b + 17f65c2）
口径与 w4_2_error_analysis.py 的 feet–tongue 臂完全一致：
  载入 MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)
  0train 训练 / 1test 测试，同一被试，只取该对两类的试次
  CSP(n_components=4, reg="ledoit_wolf", log=True, norm_trace=False)
      + LDA(solver="lsqr", shrinkage="auto")
  随机种子 42；不重新选 k

运行：
  D:\anaconda3\envs\bci\python.exe scripts\w4_3_class_pairs.py
输出：
  results/w4_class_pairs_subject.csv（逐被试 × 6 个对的准确率）
  summary 不由本脚本生成：跑完先从 CSV 独立重算，再写
  results/w4_class_pairs_summary.md

基线核验：本脚本算出的 feet–tongue 逐被试准确率必须与
results/w4_feet_tongue.csv 的 ft_within 逐项相等（容差 1e-12），
否则退出码 2、不写任何结果文件。
"""

import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

import mne
from mne.decoding import CSP
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

mne.set_log_level("ERROR")

# moabb 默认 download provider 为 "auto"，会优先走 NEMAR（nm000139）。
# 基线 w4_feet_tongue.csv 来自本地 upstream 布局
# data/MNE-bnci-data/~bci/database/001-2014/（A01T–A09E 共 18 个 .mat），
# 为保证同源并避免任何网络请求，进程内钉住 upstream。
# 用环境变量而非 set_download_provider()，后者会写入全局 MNE 配置。
os.environ["MOABB_DOWNLOAD_PROVIDER"] = "upstream"

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
RES = ROOT / "results"

np.random.seed(SEED)

SUBJECTS = list(range(1, 10))
PAIRS = [
    ("left_hand", "right_hand"),
    ("left_hand", "feet"),
    ("left_hand", "tongue"),
    ("right_hand", "feet"),
    ("right_hand", "tongue"),
    ("feet", "tongue"),
]
PAIR_COLS = ["left_right", "left_feet", "left_tongue",
             "right_feet", "right_tongue", "feet_tongue"]
FT_COL = "feet_tongue"
OTHER_COLS = [c for c in PAIR_COLS if c != FT_COL]
N_TRAIN = 144
N_TEST = 144
TOL = 1e-12
BASELINE_CSV = RES / "w4_feet_tongue.csv"
OUT_CSV = RES / "w4_class_pairs_subject.csv"


def fail(name, expected=None, actual=None):
    parts = [f"FAIL {name}"]
    if expected is not None:
        parts.append(f"期望 {expected}")
    if actual is not None:
        parts.append(f"实际 {actual}")
    print(" | ".join(parts), file=sys.stderr)
    sys.exit(2)


def make_csp(n_comp=4):
    return Pipeline([
        ("csp", CSP(n_components=n_comp, reg="ledoit_wolf", log=True, norm_trace=False)),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


def subset(X, y, keep):
    m = np.isin(y, keep)
    return X[m], y[m]


def sign_flip_p(diffs):
    diffs = np.asarray(diffs, dtype=float)
    n = diffs.size
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    means = (signs * diffs).mean(axis=1)
    obs = float(diffs.mean())
    count = int(np.sum(np.abs(means) >= abs(obs) - 1e-12))
    return count / signs.shape[0], int(signs.shape[0]), obs


def main():
    if len(PAIR_COLS) != len(PAIRS):
        fail("六个对的列名与类别对数量一致", len(PAIRS), len(PAIR_COLS))
    if not BASELINE_CSV.exists():
        fail("基线文件存在", str(BASELINE_CSV), "<缺失>")

    t0 = time.time()
    ds = BNCI2014_001()
    ds.download(path=str(DATA_DIR), accept=True, verbose=False)
    paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)

    data = {}
    for s in SUBJECTS:
        X, y, meta = paradigm.get_data(dataset=ds, subjects=[s])
        if X.shape[1] != 22:
            fail(f"通道数 被试 {s}", 22, X.shape[1])
        if X.shape[2] != 1001:
            fail(f"点数 被试 {s}", 1001, X.shape[2])
        data[s] = {}
        for sess in ("0train", "1test"):
            m = (meta["session"] == sess).to_numpy()
            data[s][sess] = (X[m], y[m])
        print(f"  被试 {s} 载入 ok", flush=True)
    t_load = time.time() - t0

    t1 = time.time()
    rows = []
    for s in SUBJECTS:
        row = {"subject": s}
        for col, pair in zip(PAIR_COLS, PAIRS):
            X_tr, y_tr = subset(*data[s]["0train"], pair)
            X_te, y_te = subset(*data[s]["1test"], pair)
            if len(y_tr) != N_TRAIN:
                fail(f"训练试次数 被试 {s} {col}", N_TRAIN, len(y_tr))
            if len(y_te) != N_TEST:
                fail(f"测试试次数 被试 {s} {col}", N_TEST, len(y_te))
            acc = float((make_csp().fit(X_tr, y_tr).predict(X_te) == y_te).mean())
            row[col] = acc
        rows.append(row)
        print(f"  被试 {s}: " + "  ".join(f"{c}={row[c]:.4f}" for c in PAIR_COLS), flush=True)
    t_comp = time.time() - t1

    df = pd.DataFrame(rows)

    # 基线核验：feet–tongue 逐被试必须与 w4_feet_tongue.csv 的 ft_within 逐项相等
    base = pd.read_csv(BASELINE_CSV)
    merged = df[["subject", FT_COL]].merge(base[["subject", "ft_within"]], on="subject")
    if len(merged) != len(SUBJECTS):
        fail("基线核验行数", len(SUBJECTS), len(merged))
    merged["diff"] = merged[FT_COL] - merged["ft_within"]
    bad = merged[merged["diff"].abs() > TOL]
    if len(bad):
        for _, r in bad.iterrows():
            print(f"FAIL 基线核验 被试 {int(r.subject)} | 期望 {r.ft_within!r} | 实际 {r[FT_COL]!r}",
                  file=sys.stderr)
        sys.exit(2)

    print()
    print("基线核验（ft_within：CSV 值 / 本次重算值 / 差）")
    for _, r in merged.iterrows():
        print(f"  被试 {int(r.subject)}: {r.ft_within!r} / {r[FT_COL]!r} / {r['diff']!r}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    # 主检验（预注册，唯一）：d_i = acc_ft,i − mean(其余五对)_i
    others_mean = df[OTHER_COLS].mean(axis=1)
    d = (df[FT_COL] - others_mean).to_numpy()
    p_val, n_perm, obs = sign_flip_p(d)

    print()
    print("=" * 70)
    print("汇总（n = %d）" % len(df))
    print("=" * 70)
    for c in PAIR_COLS:
        print(f"{c:<14} {df[c].mean():.4f} ± {df[c].std():.4f}")
    print()
    print("主检验（feet–tongue − 其余五对平均）")
    print("  逐被试 d_i: " + ", ".join(f"{v:+.4f}" for v in d))
    print(f"  组均值: {obs:+.4f}")
    print(f"  双侧符号翻转置换（穷举 {n_perm}）: p = {p_val:.6f}")
    print()
    other_means = {c: float(df[c].mean()) for c in OTHER_COLS}
    lowest = min(other_means, key=other_means.get)
    print(f"描述性附加项：其余五对中组均值最低的是 {lowest} "
          f"({other_means[lowest]:.4f})，与 feet–tongue 组均值之差 "
          f"{other_means[lowest] - float(df[FT_COL].mean()):+.4f}")
    print()
    import moabb
    from moabb.utils import get_download_provider
    print(f"环境指纹：moabb {moabb.__version__} / mne {mne.__version__} / "
          f"Python {sys.version.split()[0]} / download provider "
          f"{get_download_provider()}")
    print(f"数据目录：{DATA_DIR}")
    print(f"载入 {t_load:.1f} s；计算 {t_comp:.1f} s")
    print(f"结果已写入 {OUT_CSV}")


if __name__ == "__main__":
    main()