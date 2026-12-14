"""W1-2：下载 BNCI2014_001（BCI Competition IV 2a）被试 1 的两个 session。

只下一个被试，两个文件：A01T.mat（训练 session，T=Tue... 其实是 session 1）
和 A01E.mat（评估 session）。不下载全 9 个被试，先确认流程能跑通。

运行：
    python w1_2_download.py
"""

import time
from pathlib import Path

import moabb
from moabb.datasets import BNCI2014_001

# ---------- 1. 数据存哪 ----------
# 默认会存到 %USERPROFILE%\mne_data；显式指到项目目录里，便于备份和写进 README
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
moabb.set_download_dir(str(DATA_DIR))

# 固定用数据集官方源（TU Graz），避免 1.7.x 默认的 "auto" 先去试 NEMAR 镜像
moabb.set_download_provider("upstream")

print("下载目录 :", DATA_DIR)
print("下载源   :", moabb.get_download_provider())
print()

# ---------- 2. 看数据集自带的元信息 ----------
ds = BNCI2014_001()
print("数据集代码 :", ds.code)
print("被试列表   :", ds.subject_list)
print("session 数 :", ds.n_sessions)
print("时间窗     :", ds.interval, "(秒，相对 cue 起点)")
print("类别映射   :", ds.event_id)
print()

# ---------- 3. 下载被试 1 ----------
t0 = time.time()
ds.download(subject_list=[1], path=str(DATA_DIR), accept=True)
elapsed = time.time() - t0

print()
print(f"下载结束，用时 {elapsed:.1f} 秒")

# ---------- 4. 确认文件真的落地了 ----------
print("\n数据文件：")
total_mb = 0.0
for p in sorted(DATA_DIR.rglob("*.mat")):
    mb = p.stat().st_size / 1e6
    total_mb += mb
    print(f"  {p.name:12s} {mb:7.1f} MB   {p}")
print(f"  合计 {total_mb:.1f} MB")
print("\n如果上面两行都在（A01T.mat / A01E.mat），W1-2 就完成了。")
