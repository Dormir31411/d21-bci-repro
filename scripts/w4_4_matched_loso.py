r"""
W4-4  匹配条件下的换人诊断：训练量与训练被试数对齐后，换人条件是否仍低于同人

协议：W4_4_PROTOCOL.md（预注册；跑前修订见协议同名小节）
口径与 w3_3_all_subjects.py / w4_1_loso.py 一致：
  载入 MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)
  session 键 0train / 1test，按 meta['session'] 整块切
  CSP(n_components=..., reg='ledoit_wolf', log=True, norm_trace=False)
      + LDA(solver='lsqr', shrinkage='auto')
  Covariances(estimator='lwf') -> TangentSpace(metric='riemann')
      + LogisticRegression(max_iter=2000, random_state=42)
  随机种子 42；不重选成分数

主条件（预注册唯一检验）：对每一对 (j, k)，训练 = 被试 j 的 0train 全部 288 条，
  测试 = 被试 k 的 1test（换人 + 换记录）与 k 的 0train（只换人）。
  CSP 成分数取 n_comp[j]（results/w2_csp_all_subjects.csv，与 w3 同口径）。
  对角格 j == k 只算 1test 列，用于与 results/w3_three_methods.csv 的
  csp_cross / ts_cross 逐项核验（容差 1e-12）；不通过即退出码 2、不写任何结果文件。
  主检验只对 CSP+LDA 做：d_i = mean_{j != i} acc(i 的 1test | 训练 j) - acc_同人(i 的 1test)，
  对 9 个 d_i 做双侧符号翻转置换检验，穷举 2^9 = 512，alpha = 0.05。
  切空间+LR 的 d_i 与两列均值/标准差照常输出，只作描述性。

次要条件（描述性，不做检验）：其余 8 人 0train 池（2304 条）按类别分层下采样到 288 条，
  固定 8 个 CSP 成分（与 w4_1 原 LOSO 同口径），重复 10 次，
  测试留出被试 k 的 1test 与 0train。

运行：
  D:\anaconda3\envs\bci\python.exe scripts/w4_4_matched_loso.py
  D:\anaconda3\envs\bci\python.exe scripts/w4_4_matched_loso.py --summary-only
输出：
  results/w4_matched_loso_pair.csv     逐格明细（condition / rep / train_subject / test_subject）
  results/w4_matched_loso_subject.csv  逐被试聚合
  results/w4_matched_loso_summary.md   由 --summary-only 从 CSV 独立重算后写出
"""

import argparse
import itertools
import os
import sys
import time
from datetime import date
from pathlib import Path

# moabb 默认 download provider 为 auto，会优先走 NEMAR（nm000139）。
# 基线 w3_three_methods.csv 来自本地 upstream 布局
# data/MNE-bnci-data/~bci/database/001-2014/（A01T–A09E 共 18 个 .mat），
# 为保证同源并避免任何网络请求，进程内钉住 upstream。
# 用环境变量而非 set_download_provider()，后者会写入全局 MNE 配置。
os.environ['MOABB_DOWNLOAD_PROVIDER'] = 'upstream'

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

mne.set_log_level('ERROR')

SEED = 42
ALPHA = 0.05
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / 'data'
RES = ROOT / 'results'

np.random.seed(SEED)

SUBJECTS = list(range(1, 10))
CLASSES = ['feet', 'left_hand', 'right_hand', 'tongue']
N_TRIAL = 288
TARGET = 288
N_REPS = 10
N_CSP_SECONDARY = 8
TOL = 1e-12

W2_CSV = RES / 'w2_csp_all_subjects.csv'
W3_CSV = RES / 'w3_three_methods.csv'
W4_CSV = RES / 'w4_loso.csv'
PAIR_CSV = RES / 'w4_matched_loso_pair.csv'
SUBJ_CSV = RES / 'w4_matched_loso_subject.csv'
SUMMARY_MD = RES / 'w4_matched_loso_summary.md'

PAIR_COLS = ['condition', 'rep', 'train_subject', 'test_subject', 'n_comp',
             'csp_1test', 'csp_0train', 'ts_1test', 'ts_0train']


def fail(name, expected=None, actual=None):
    parts = ['FAIL ' + str(name)]
    if expected is not None:
        parts.append('期望 ' + str(expected))
    if actual is not None:
        parts.append('实际 ' + str(actual))
    print(' | '.join(parts), file=sys.stderr)
    sys.exit(2)


def make_csp(n_comp):
    return Pipeline([
        ('csp', CSP(n_components=n_comp, reg='ledoit_wolf', log=True, norm_trace=False)),
        ('lda', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')),
    ])


def make_ts():
    return Pipeline([
        ('ts', TangentSpace(metric='riemann')),
        ('lr', LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def stratified_subsample(y, target, rng):
    """按类别分层抽 target 条（与 scripts/w5_matched_gap.py 同口径）。"""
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


def sign_flip_p(diffs):
    diffs = np.asarray(diffs, dtype=float)
    n = diffs.size
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    means = (signs * diffs).mean(axis=1)
    obs = float(diffs.mean())
    count = int(np.sum(np.abs(means) >= abs(obs) - 1e-12))
    return count / signs.shape[0], int(signs.shape[0]), obs


def fmt_mean_sd(values):
    v = pd.Series(np.asarray(values, dtype=float))
    return '%.4f ± %.4f' % (v.mean(), v.std())


def run_experiment():
    from moabb.utils import get_download_provider
    if get_download_provider() != 'upstream':
        fail('download provider', 'upstream', get_download_provider())
    for f in (W2_CSV, W3_CSV, W4_CSV):
        if not f.exists():
            fail('输入文件存在', f.name, '<缺失>')
    w2 = pd.read_csv(W2_CSV)
    n_comp_by_subject = {int(s): int(n) for s, n in zip(w2['subject'], w2['n_components'])}
    for s in SUBJECTS:
        if s not in n_comp_by_subject:
            fail('成分数存在', '被试 %d' % s, '<缺失>')

    t0 = time.time()
    ds = BNCI2014_001()
    ds.download(path=str(DATA_DIR), accept=True, verbose=False)
    paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)

    data = {}
    for s in SUBJECTS:
        X, y, meta = paradigm.get_data(dataset=ds, subjects=[s])
        if X.shape[1] != 22:
            fail('通道数 被试 %d' % s, 22, X.shape[1])
        if X.shape[2] != 1001:
            fail('点数 被试 %d' % s, 1001, X.shape[2])
        block = {}
        for sess in ('0train', '1test'):
            m = (meta['session'] == sess).to_numpy()
            block[sess] = (X[m], y[m])
            if len(block[sess][1]) != N_TRIAL:
                fail('试次数 被试 %d %s' % (s, sess), N_TRIAL, len(block[sess][1]))
        cov = Covariances(estimator='lwf')
        data[s] = {
            '0train': block['0train'],
            '1test': block['1test'],
            'C_0train': cov.fit_transform(block['0train'][0]),
            'C_1test': cov.transform(block['1test'][0]),
        }
        print('  被试 %d 载入 ok' % s, flush=True)
    t_load = time.time() - t0

    t1 = time.time()
    rows = []
    for k in SUBJECTS:
        for j in SUBJECTS:
            n_comp = n_comp_by_subject[j]
            X_tr, y_tr = data[j]['0train']
            C_tr = data[j]['C_0train']
            csp = make_csp(n_comp).fit(X_tr, y_tr)
            ts = make_ts().fit(C_tr, y_tr)

            X_te, y_te = data[k]['1test']
            C_te = data[k]['C_1test']
            row = {
                'condition': 'main',
                'rep': -1,
                'train_subject': j,
                'test_subject': k,
                'n_comp': n_comp,
                'csp_1test': float((csp.predict(X_te) == y_te).mean()),
                'csp_0train': np.nan,
                'ts_1test': float((ts.predict(C_te) == y_te).mean()),
                'ts_0train': np.nan,
            }
            if j != k:
                X_te2, y_te2 = data[k]['0train']
                C_te2 = data[k]['C_0train']
                row['csp_0train'] = float((csp.predict(X_te2) == y_te2).mean())
                row['ts_0train'] = float((ts.predict(C_te2) == y_te2).mean())
            rows.append(row)
        print('  主条件 测试被试 %d 完成' % k, flush=True)
    t_main = time.time() - t1

    pair_main = pd.DataFrame(rows)[PAIR_COLS]

    # 对角格核验：先于任何写文件；不通过即退出码 2
    w3 = pd.read_csv(W3_CSV)
    diag = pair_main[pair_main['train_subject'] == pair_main['test_subject']]
    merged = diag[['test_subject', 'csp_1test', 'ts_1test']].merge(
        w3[['subject', 'csp_cross', 'ts_cross']],
        left_on='test_subject', right_on='subject')
    if len(merged) != len(SUBJECTS):
        fail('对角格核验行数', len(SUBJECTS), len(merged))
    csp_diff = (merged['csp_1test'] - merged['csp_cross']).abs()
    ts_diff = (merged['ts_1test'] - merged['ts_cross']).abs()
    bad = merged[(csp_diff > TOL) | (ts_diff > TOL)]
    if len(bad):
        for _, r in bad.iterrows():
            print('FAIL 对角格核验 被试 %d | csp 期望 %r 实际 %r | ts 期望 %r 实际 %r'
                  % (int(r['test_subject']), r['csp_cross'], r['csp_1test'],
                     r['ts_cross'], r['ts_1test']), file=sys.stderr)
        sys.exit(2)
    print('对角格核验通过（容差 1e-12）', flush=True)

    t2 = time.time()
    X_all = np.concatenate([data[s]['0train'][0] for s in SUBJECTS])
    y_all = np.concatenate([data[s]['0train'][1] for s in SUBJECTS])
    C_all = np.concatenate([data[s]['C_0train'] for s in SUBJECTS])
    subj_all = np.concatenate([[s] * N_TRIAL for s in SUBJECTS])

    sec_rows = []
    for k in SUBJECTS:
        m = subj_all != k
        X_pool, y_pool, C_pool = X_all[m], y_all[m], C_all[m]
        if len(y_pool) != 8 * N_TRIAL:
            fail('8 人池试次数 被试 %d' % k, 8 * N_TRIAL, len(y_pool))
        X_te, y_te = data[k]['1test']
        C_te = data[k]['C_1test']
        X_te2, y_te2 = data[k]['0train']
        C_te2 = data[k]['C_0train']
        for rep in range(N_REPS):
            rng = np.random.default_rng(SEED + 1000 * k + rep)
            idx = stratified_subsample(y_pool, TARGET, rng)
            if len(idx) != TARGET:
                fail('下采样试次数 被试 %d rep %d' % (k, rep), TARGET, len(idx))
            csp = make_csp(N_CSP_SECONDARY).fit(X_pool[idx], y_pool[idx])
            ts = make_ts().fit(C_pool[idx], y_pool[idx])
            sec_rows.append({
                'condition': 'secondary',
                'rep': rep,
                'train_subject': np.nan,
                'test_subject': k,
                'n_comp': N_CSP_SECONDARY,
                'csp_1test': float((csp.predict(X_te) == y_te).mean()),
                'csp_0train': float((csp.predict(X_te2) == y_te2).mean()),
                'ts_1test': float((ts.predict(C_te) == y_te).mean()),
                'ts_0train': float((ts.predict(C_te2) == y_te2).mean()),
            })
        print('  次要条件 留出被试 %d 完成' % k, flush=True)
    t_sec = time.time() - t2

    pair_sec = pd.DataFrame(sec_rows)[PAIR_COLS]
    pair_all = pd.concat([pair_main, pair_sec], ignore_index=True)

    off = pair_main[pair_main['train_subject'] != pair_main['test_subject']]
    main_agg = off.groupby('test_subject')[['csp_1test', 'csp_0train', 'ts_1test', 'ts_0train']].mean()
    sec_agg = pair_sec.groupby('test_subject')[['csp_1test', 'csp_0train', 'ts_1test', 'ts_0train']].mean()

    w3_by = w3.set_index('subject')
    w4_by = pd.read_csv(W4_CSV).set_index('subject')

    subj_rows = []
    for s in SUBJECTS:
        subj_rows.append({
            'subject': s,
            'csp_main_1test': float(main_agg.loc[s, 'csp_1test']),
            'csp_main_0train': float(main_agg.loc[s, 'csp_0train']),
            'ts_main_1test': float(main_agg.loc[s, 'ts_1test']),
            'ts_main_0train': float(main_agg.loc[s, 'ts_0train']),
            'csp_sec_1test': float(sec_agg.loc[s, 'csp_1test']),
            'csp_sec_0train': float(sec_agg.loc[s, 'csp_0train']),
            'ts_sec_1test': float(sec_agg.loc[s, 'ts_1test']),
            'ts_sec_0train': float(sec_agg.loc[s, 'ts_0train']),
            'csp_same_1test': float(w3_by.loc[s, 'csp_cross']),
            'ts_same_1test': float(w3_by.loc[s, 'ts_cross']),
            'csp_loso_cs': float(w4_by.loc[s, 'csp_loso_cs']),
            'csp_loso_ss': float(w4_by.loc[s, 'csp_loso_ss']),
            'ts_loso_cs': float(w4_by.loc[s, 'ts_loso_cs']),
            'ts_loso_ss': float(w4_by.loc[s, 'ts_loso_ss']),
        })
    subj_df = pd.DataFrame(subj_rows)
    subj_df['d_csp'] = subj_df['csp_main_1test'] - subj_df['csp_same_1test']
    subj_df['d_ts'] = subj_df['ts_main_1test'] - subj_df['ts_same_1test']

    RES.mkdir(parents=True, exist_ok=True)
    pair_all.to_csv(PAIR_CSV, index=False)
    subj_df.to_csv(SUBJ_CSV, index=False)

    print()
    print('=' * 74)
    print('W4-4 完成')
    print('=' * 74)
    print('载入 %.1f s；主条件 %.1f s；次要条件 %.1f s' % (t_load, t_main, t_sec))
    print('主条件换人 1test：CSP %s | 切空间 %s'
          % (fmt_mean_sd(subj_df['csp_main_1test']), fmt_mean_sd(subj_df['ts_main_1test'])))
    print('已写入 %s' % PAIR_CSV.name)
    print('已写入 %s' % SUBJ_CSV.name)
    print('summary 需另行生成：加 --summary-only 从 CSV 独立重算')


def write_summary():
    for f in (PAIR_CSV, SUBJ_CSV, W3_CSV, W4_CSV):
        if not f.exists():
            fail('汇总所需文件存在', f.name, '<缺失>')
    pair = pd.read_csv(PAIR_CSV)
    subj = pd.read_csv(SUBJ_CSV)
    w3 = pd.read_csv(W3_CSV).set_index('subject')
    w4 = pd.read_csv(W4_CSV).set_index('subject')

    main = pair[pair['condition'] == 'main']
    diag = main[main['train_subject'] == main['test_subject']]
    off = main[main['train_subject'] != main['test_subject']]
    sec = pair[pair['condition'] == 'secondary']

    n_off_expect = len(SUBJECTS) * (len(SUBJECTS) - 1)
    if len(diag) != len(SUBJECTS):
        fail('对角格行数', len(SUBJECTS), len(diag))
    if len(off) != n_off_expect:
        fail('非对角格行数', n_off_expect, len(off))
    if len(sec) != len(SUBJECTS) * N_REPS:
        fail('次要条件行数', len(SUBJECTS) * N_REPS, len(sec))

    cols = ['csp_1test', 'csp_0train', 'ts_1test', 'ts_0train']
    main_agg = off.groupby('test_subject')[cols].mean()
    sec_agg = sec.groupby('test_subject')[cols].mean()

    # 与 subject CSV 交叉核对：summary 只用从 pair CSV 重算出来的值
    recheck = pd.DataFrame({
        'subject': SUBJECTS,
        'csp_main_1test': [float(main_agg.loc[s, 'csp_1test']) for s in SUBJECTS],
        'csp_main_0train': [float(main_agg.loc[s, 'csp_0train']) for s in SUBJECTS],
        'ts_main_1test': [float(main_agg.loc[s, 'ts_1test']) for s in SUBJECTS],
        'ts_main_0train': [float(main_agg.loc[s, 'ts_0train']) for s in SUBJECTS],
        'csp_sec_1test': [float(sec_agg.loc[s, 'csp_1test']) for s in SUBJECTS],
        'csp_sec_0train': [float(sec_agg.loc[s, 'csp_0train']) for s in SUBJECTS],
        'ts_sec_1test': [float(sec_agg.loc[s, 'ts_1test']) for s in SUBJECTS],
        'ts_sec_0train': [float(sec_agg.loc[s, 'ts_0train']) for s in SUBJECTS],
    })
    merged = recheck.merge(subj, on='subject', suffixes=('_re', '_csv'))
    if len(merged) != len(SUBJECTS):
        fail('交叉核对行数', len(SUBJECTS), len(merged))
    for c in recheck.columns:
        if c == 'subject':
            continue
        d = (merged[c + '_re'] - merged[c + '_csv']).abs()
        if float(d.max()) > TOL:
            fail('subject CSV 交叉核对 ' + c, '<= 1e-12', float(d.max()))

    csp_main_1 = np.array([float(main_agg.loc[s, 'csp_1test']) for s in SUBJECTS])
    ts_main_1 = np.array([float(main_agg.loc[s, 'ts_1test']) for s in SUBJECTS])
    csp_main_0 = np.array([float(main_agg.loc[s, 'csp_0train']) for s in SUBJECTS])
    ts_main_0 = np.array([float(main_agg.loc[s, 'ts_0train']) for s in SUBJECTS])
    csp_sec_1 = np.array([float(sec_agg.loc[s, 'csp_1test']) for s in SUBJECTS])
    ts_sec_1 = np.array([float(sec_agg.loc[s, 'ts_1test']) for s in SUBJECTS])
    csp_sec_0 = np.array([float(sec_agg.loc[s, 'csp_0train']) for s in SUBJECTS])
    ts_sec_0 = np.array([float(sec_agg.loc[s, 'ts_0train']) for s in SUBJECTS])
    csp_same = np.array([float(w3.loc[s, 'csp_cross']) for s in SUBJECTS])
    ts_same = np.array([float(w3.loc[s, 'ts_cross']) for s in SUBJECTS])
    d_csp = csp_main_1 - csp_same
    d_ts = ts_main_1 - ts_same
    p_val, n_perm, obs = sign_flip_p(d_csp)
    n_lower = int((d_csp < 0).sum())
    if p_val < ALPHA:
        sentence = ('观察到匹配后换人条件仍低于同人跨 session' if obs < 0
                    else '观察到匹配后换人条件高于同人跨 session')
    else:
        sentence = '未观察到差异'

    diag_lines = []
    for s in SUBJECTS:
        r = diag[diag['test_subject'] == s].iloc[0]
        csp_csv = float(w3.loc[s, 'csp_cross'])
        ts_csv = float(w3.loc[s, 'ts_cross'])
        csp_now = float(r['csp_1test'])
        ts_now = float(r['ts_1test'])
        diag_lines.append('| %d | %r | %r | %r | %r | %r | %r |' % (
            s, csp_csv, csp_now, csp_now - csp_csv, ts_csv, ts_now, ts_now - ts_csv))

    import moabb
    import pyriemann
    import scipy
    import sklearn
    from moabb.utils import get_download_provider

    n_subj = len(SUBJECTS)
    d_csp_list = ', '.join('%+.4f' % v for v in d_csp)
    obs_str = '%+.4f' % obs
    p_str = '%.6f' % p_val
    diag_block = '\n'.join(diag_lines)

    summary = f"""# 匹配条件下的换人诊断：训练量与训练被试数对齐后，换人条件是否仍低于同人

生成：{date.today().isoformat()}；被试：{SUBJECTS}（n = {n_subj}）
脚本：scripts/w4_4_matched_loso.py；协议：W4_4_PROTOCOL.md（预注册；跑前修订见协议同名小节）
本文件由 `--summary-only` 从 CSV 独立重算后写出，不使用运行时的内存值。

## 环境指纹

| 项 | 值 |
|---|---|
| Python | {sys.version.split()[0]} |
| moabb / mne | {moabb.__version__} / {mne.__version__} |
| numpy / pandas / scikit-learn / pyriemann / scipy | {np.__version__} / {pd.__version__} / {sklearn.__version__} / {pyriemann.__version__} / {scipy.__version__} |
| download provider | {get_download_provider()}（进程内钉住） |
| 数据目录 | `../../data`（仓库外，未纳入版本控制） |

## 对角格核验（j = k：训练被试 = 测试被试）

| 被试 | CSP：w3 值 | CSP：本次重算 | 差 | 切空间：w3 值 | 切空间：本次重算 | 差 |
|---|---|---|---|---|---|---|
{diag_block}

容差 1e-12；全部通过才继续写结论。核验在脚本内先于任何写文件执行，不通过即退出码 2、不写任何结果文件。

## 主条件（单训练被试、288 条、1 名训练被试）

| 方法 | 换人 1test | 同人 1test（w3） | 差（换人 − 同人） |
|---|---|---|---|
| CSP+LDA | {fmt_mean_sd(csp_main_1)} | {fmt_mean_sd(csp_same)} | {fmt_mean_sd(d_csp)} |
| 切空间+LR | {fmt_mean_sd(ts_main_1)} | {fmt_mean_sd(ts_same)} | {fmt_mean_sd(d_ts)} |

逐被试见 w4_matched_loso_subject.csv；逐格明细见 w4_matched_loso_pair.csv。

## 主检验（预注册，唯一；CSP+LDA）

- 逐被试 d_i（换人 − 同人，CSP+LDA，1test）：{d_csp_list}
- 组均值：{obs_str}；换人条件低于同人的被试数：{n_lower}/{n_subj}
- 双侧符号翻转置换检验（穷举 {n_perm} 种符号组合）：p = {p_str}；α = {ALPHA}
- 结论句：**{sentence}**

切空间+LR 的 d_i 与两列均值/标准差只作描述性，不做检验、不进入结论句式（协议跑前修订第 1 条）。

## 只换人那一列（测试 = 留出被试的 0train；描述性，不做检验）

| 方法 | 换人 0train |
|---|---|
| CSP+LDA | {fmt_mean_sd(csp_main_0)} |
| 切空间+LR | {fmt_mean_sd(ts_main_0)} |

这一列没有同口径的同人参考：results/w2_csp_all_subjects.csv 的 cv_acc 是 0train 内 5 折，每折训练量约 230，与本条件的 288 不同；切空间没有已发布的 0train 内 CV 数字。因此不与任何同人数字相减。

## 次要条件（8 人池按类别分层下采样到 288 条、固定 8 成分、10 次重复；描述性，不做检验）

| 方法 | 1test | 0train |
|---|---|---|
| CSP+LDA | {fmt_mean_sd(csp_sec_1)} | {fmt_mean_sd(csp_sec_0)} |
| 切空间+LR | {fmt_mean_sd(ts_sec_1)} | {fmt_mean_sd(ts_sec_0)} |

## 参考列（原 LOSO，results/w4_loso.csv；不重跑、不检验）

| 方法 | 换人+换记录（1test） | 只换人（0train） |
|---|---|---|
| CSP+LDA | {fmt_mean_sd(w4['csp_loso_cs'])} | {fmt_mean_sd(w4['csp_loso_ss'])} |
| 切空间+LR | {fmt_mean_sd(w4['ts_loso_cs'])} | {fmt_mean_sd(w4['ts_loso_ss'])} |

主条件与原 LOSO 的成分数规则不同（n_comp[j] 对固定 8），两列只作并列阅读，不可相减。

## 口径与限制（与 W4_4_PROTOCOL.md 同源）

1. 匹配后仍不能称为纯「换人损失」：训练量与训练被试数已对齐，剩下的差别是训练被试的身份，但这是单次固定分析、n = 9、无随机化，差值只能称为「换人条件下相对同人跨 session 的准确率差」。
2. 「换人」与「换记录」仍不能排序：主条件只在 1test 上与同人对照；只换人那一列缺同口径的同人参考，且 0train 与 1test 本身难度也不同（HANDOFF.md 记 0train 内 CV 0.6578 低于 1test 内 CV 0.6918）。本诊断不回答「换人损失是否大于换记录损失」，报告里那句限制句不能因为本实验而删掉。
3. 主条件与原 LOSO 的成分数规则不同（n_comp[j] 对固定 8），两列只能并列阅读，不可相减。
4. 主条件的 8 个训练被试取平均后再进入检验；配对 (j, k) 不是独立样本，不能当作 n = 72。
5. 次要条件保留 8 人训练池、只对齐训练量，因此它与主条件之间同时差着「训练被试数」与「成分数规则」，不构成对训练被试数效应的干净估计。
6. n = 9，p 值不包装成「强显著」。
7. 本实验是 P2 诊断，不是主结果；不改变 v1 的任何结论。
"""

    SUMMARY_MD.write_text(summary, encoding='utf-8')

    print()
    print('=' * 74)
    print('W4-4 汇总（n = %d）' % n_subj)
    print('=' * 74)
    print('主条件换人 1test：CSP %s | 切空间 %s'
          % (fmt_mean_sd(csp_main_1), fmt_mean_sd(ts_main_1)))
    print('同人 1test（w3）：CSP %s | 切空间 %s'
          % (fmt_mean_sd(csp_same), fmt_mean_sd(ts_same)))
    print('主检验（CSP+LDA）：d 均值 %s，%d/%d 低于同人，p = %s'
          % (obs_str, n_lower, n_subj, p_str))
    print('结论句：%s' % sentence)
    print('已写入 %s' % SUMMARY_MD.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary-only', action='store_true',
                        help='只从 CSV 独立重算并写 summary，不重跑实验')
    args = parser.parse_args()
    if args.summary_only:
        write_summary()
    else:
        run_experiment()


if __name__ == '__main__':
    main()
