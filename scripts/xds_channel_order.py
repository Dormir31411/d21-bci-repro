"""生成 2a 的通道顺序契约 config/channel_order_2a.json。

只读：在 bci 环境跑一次，不安装、不升级、不下载（脚本内拦截全部 HTTP 请求，
moabb 一旦想下载就报错退出）。

用法：
    D:\\anaconda3\\envs\\bci\\python.exe scripts\\xds_channel_order.py
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent.parent / "data"
OUT = ROOT / "config" / "channel_order_2a.json"

# 与 scripts/w1_4_plots.py:74-75 的作图名单一致；只用于比对，不作为顺序来源
W1_4_LIST = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
]


class NetworkBlocked(RuntimeError):
    pass


def _blocked(*args, **kwargs):
    raise NetworkBlocked("本脚本只读：检测到网络请求，已中止")


import requests
import urllib.request

requests.adapters.HTTPAdapter.send = _blocked
urllib.request.urlopen = _blocked

import mne
import moabb
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

mne.set_log_level("ERROR")

moabb.set_download_dir(str(DATA_DIR))
moabb.set_download_provider("upstream")

ds = BNCI2014_001()
paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)

sig = inspect.signature(paradigm.get_data)
if "return_epochs" not in sig.parameters:
    print("ERROR: 此版本 moabb 的 get_data 不支持 return_epochs：", sig)
    sys.exit(2)

X, y, meta = paradigm.get_data(dataset=ds, subjects=[1], return_epochs=True)
ch_names = list(X.info["ch_names"])

assert len(ch_names) == 22, f"期望 22 个 EEG 通道，实际 {len(ch_names)}"

extra = sorted(set(ch_names) - set(W1_4_LIST))
missing = sorted(set(W1_4_LIST) - set(ch_names))
order_matches = ch_names == W1_4_LIST

payload = {
    "dataset": "BNCI2014_001",
    "generated": date.today().isoformat(),
    "moabb_version": moabb.__version__,
    "mne_version": mne.__version__,
    "python": sys.version.split()[0],
    "source": "paradigm.get_data(return_epochs=True)",
    "sfreq": float(X.info["sfreq"]),
    "n_channels": len(ch_names),
    "n_times": int(X.times.size),
    "n_epochs": int(len(X)),
    "ch_names": ch_names,
    "order_matches_w1_4_list": order_matches,
    "w1_4_list_source": "scripts/w1_4_plots.py:74-75",
    "ch_names_sha256": hashlib.sha256(
        json.dumps(ch_names, ensure_ascii=False).encode("utf-8")
    ).hexdigest(),
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print(json.dumps(payload, ensure_ascii=False, indent=2))
print(f"\n已写入 {OUT}")
if extra or missing:
    print(f"!! 与 w1_4 名单的集合不一致：多出 {extra}，缺少 {missing}")
if not order_matches:
    print("!! 顺序与 w1_4_plots.py 的名单不一致：只记录事实，不动 v1 的图与 CSV（记入内部修订清单）。")
