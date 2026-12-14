"""XDS 摆放：把已下载的 Wang2025 sub-NN 的 4 个 .mat 摆到 moabb 自己的目标路径。

只传被试号。本脚本不下载（全程拦截网络请求），不覆盖已有文件：

  * 目标路径按 moabb 自己的 dl._normalize_destination + dl._sanitize_path 计算，
    不自己拼字符串；import 后断言这两个函数存在。
  * 用 sub-01 的 URL 断言算出的相对路径等于实测值
    datasets/Jiaheng-Wang/ZJU-MI-EEG/resolve/main/MI4/sub-01/s1_calibration.mat；
    任一不符即报错退出，不静默 fallback 到自己拼的路径。
  * 幂等：目标已存在且大小一致则跳过；大小不一致即报错，不覆盖。
  * 跨卷时 os.link 失败回退 shutil.copy2，并提示会占双倍盘。
  * --verify：先直接读摆好的 .mat 断言形状与标签，再用 Wang2025().get_data()
    在零网络下断言 session / run / 事件数 / 每类 trial 数。

用法（在冒烟 venv 里跑，moabb 1.8.0）：
    python scripts/xds_place_subject.py --subject 1 --verify

数据与镜像都落在仓库外：源默认 %TEMP%/xds-smoke/data（snapshot_download 布局），
目标根默认读环境变量 MNE_DATASETS_WANG2025_PATH，可用 --mirror-root 覆盖。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from datetime import date
from pathlib import Path

DEFAULT_SRC_ROOT = Path(os.environ.get("TEMP", ".")) / "xds-smoke" / "data"
DEFAULT_VERIFY_OUT = Path(os.environ.get("TEMP", ".")) / "xds-smoke" / "verify"

# 冒烟二级实测值（sub-01）：不含主机名的相对路径
EXPECTED_REL_SUB01 = (
    "datasets/Jiaheng-Wang/ZJU-MI-EEG/resolve/main/MI4/sub-01/s1_calibration.mat"
)
EXPECTED_RUN_FILES = (
    "s1_calibration.mat",
    "s1_feedback.mat",
    "s2_calibration.mat",
    "s2_feedback.mat",
)
URL_MARKER = "/resolve/main/"

NETWORK_ATTEMPTS: list[str] = []


class NetworkBlocked(RuntimeError):
    """本脚本只摆放、不下载：检测到网络请求即中止。"""


def install_network_guard() -> None:
    import urllib.request

    import requests

    def _send(self, request, *args, **kwargs):
        url = str(getattr(request, "url", request))
        NETWORK_ATTEMPTS.append(url)
        raise NetworkBlocked(f"检测到网络请求，已中止：{url}")

    def _urlopen(url, *args, **kwargs):
        NETWORK_ATTEMPTS.append(str(url))
        raise NetworkBlocked(f"检测到网络请求，已中止：{url}")

    requests.adapters.HTTPAdapter.send = _send
    urllib.request.urlopen = _urlopen


install_network_guard()

import mne  # noqa: E402
import moabb  # noqa: E402
from moabb.datasets import Wang2025  # noqa: E402
from moabb.datasets import download as dl  # noqa: E402

mne.set_log_level("ERROR")


def fail(subject, assertion: str, expected, actual) -> None:
    """失败即停：报出被试号、断言名、期望值与实际值，不跳过被试。"""
    who = f"sub-{subject:02d}" if isinstance(subject, int) else "全局"
    print(f"FAIL {who} | {assertion} | 期望 {expected} | 实际 {actual}", file=sys.stderr)
    sys.exit(2)


def capture_urls(ds, subject: int) -> list[dict]:
    """用 moabb 自己的 data_path 取 URL：临时替换 dl.data_dl，只记录不下载。"""
    captured: list[dict] = []
    original = dl.data_dl

    def _record(*args, **kwargs):
        captured.append(
            {
                "url": args[0] if len(args) > 0 else kwargs.get("url"),
                "sign": args[1] if len(args) > 1 else kwargs.get("sign"),
                "path": args[2] if len(args) > 2 else kwargs.get("path"),
                "force_update": (
                    args[3] if len(args) > 3 else kwargs.get("force_update", False)
                ),
                "fname": kwargs.get("fname"),
            }
        )
        return f"<captured:{captured[-1]['url']}>"

    dl.data_dl = _record
    try:
        ds.data_path(subject)
    finally:
        dl.data_dl = original
    return captured


def verify(subject: int, ds, files: list[dict], verify_out: Path) -> dict:
    """直接读 .mat 断言形状与标签，再在零网络下跑 get_data 断言结构。"""
    import numpy as np
    import scipy.io as sio

    names_by_code = {int(v): k for k, v in ds.event_id.items()}
    mat_rows = []
    for item in files:
        name = item["name"]
        expected_trials = 240 if "calibration" in name else 160
        try:
            mat = sio.loadmat(str(item["dest"]), variable_names=["EEG_data", "labels"])
            data = mat["EEG_data"]
            labels = np.asarray(mat["labels"]).ravel()
        except Exception as exc:  # noqa: BLE001
            fail(subject, f"读 .mat {name}", "EEG_data + labels",
                 f"{type(exc).__name__}: {exc}")
        if tuple(data.shape) != (62, 1280, expected_trials):
            fail(subject, f"EEG_data 形状 {name}",
                 f"(62, 1280, {expected_trials})", str(tuple(data.shape)))
        if labels.shape != (expected_trials,):
            fail(subject, f"labels 长度 {name}", expected_trials, labels.shape)
        codes, counts = np.unique(labels, return_counts=True)
        per_class = {
            names_by_code.get(int(c), str(int(c))): int(n)
            for c, n in zip(codes, counts)
        }
        expected_per_class = expected_trials // 4
        if set(per_class) != set(ds.event_id) or any(
            v != expected_per_class for v in per_class.values()
        ):
            fail(subject, f"每类 trial 数 {name}",
                 f"四类各 {expected_per_class}", per_class)
        mat_rows.append(
            {
                "file": name,
                "eeg_data_shape": list(data.shape),
                "dtype": str(data.dtype),
                "labels_len": int(labels.size),
                "per_class": per_class,
                "bytes": int(item["bytes"]),
            }
        )
        del mat, data, labels
        gc.collect()

    t0 = time.time()
    try:
        loaded = ds.get_data(subjects=[subject])
    except NetworkBlocked:
        fail(subject, "零网络请求", 0,
             f"{len(NETWORK_ATTEMPTS)} 次：{NETWORK_ATTEMPTS[:3]}")
    load_s = round(time.time() - t0, 1)
    if NETWORK_ATTEMPTS:
        fail(subject, "零网络请求", 0,
             f"{len(NETWORK_ATTEMPTS)} 次：{NETWORK_ATTEMPTS[:3]}")

    keys = list(loaded.keys())
    if keys != [subject]:
        fail(subject, "get_data 返回的被试键", [subject], keys)
    sessions = loaded[subject]
    if sorted(sessions.keys()) != ["0", "1"]:
        fail(subject, "session 键", ["0", "1"], sorted(sessions.keys()))

    run_rows = []
    for sess in ("0", "1"):
        runs = sessions[sess]
        if sorted(runs.keys()) != ["0calibration", "1feedback"]:
            fail(subject, f"session {sess} 的 run 键",
                 ["0calibration", "1feedback"], sorted(runs.keys()))
        for run_key in ("0calibration", "1feedback"):
            raw = runs[run_key]
            expected_events = 240 if run_key == "0calibration" else 160
            if float(raw.info["sfreq"]) != 256.0:
                fail(subject, f"sfreq s{sess}/{run_key}", 256.0, raw.info["sfreq"])
            if "STI 014" not in raw.ch_names:
                fail(subject, f"stim 通道 s{sess}/{run_key}", "STI 014 在", "不在")
            n_eeg = len([c for c in raw.ch_names if c != "STI 014"])
            if n_eeg != 62:
                fail(subject, f"EEG 通道数 s{sess}/{run_key}", 62, n_eeg)
            events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
            if len(events) != expected_events:
                fail(subject, f"事件数 s{sess}/{run_key}", expected_events,
                     len(events))
            codes, counts = np.unique(events[:, 2], return_counts=True)
            per_class = {
                names_by_code.get(int(c), str(int(c))): int(n)
                for c, n in zip(codes, counts)
            }
            expected_per_class = expected_events // 4
            if set(per_class) != set(ds.event_id) or any(
                v != expected_per_class for v in per_class.values()
            ):
                fail(subject, f"每类事件数 s{sess}/{run_key}",
                     f"四类各 {expected_per_class}", per_class)
            spacing = sorted({int(d) for d in np.diff(events[:, 0])})
            run_rows.append(
                {
                    "session": sess,
                    "run": run_key,
                    "sfreq": float(raw.info["sfreq"]),
                    "n_eeg_channels": n_eeg,
                    "n_times": int(raw.n_times),
                    "n_events": int(len(events)),
                    "per_class": per_class,
                    "event_spacing_unique": spacing,
                }
            )
    del loaded, sessions
    gc.collect()

    record = {
        "subject": subject,
        "verified": date.today().isoformat(),
        "mat_files": mat_rows,
        "runs": run_rows,
        "load_seconds": load_s,
        "network_attempts": NETWORK_ATTEMPTS,
    }
    verify_out.mkdir(parents=True, exist_ok=True)
    out_path = verify_out / f"sub-{subject:02d}.json"
    out_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    record["written_to"] = out_path.as_posix()
    return record


def update_check_csv(path: Path, record: dict, payload: dict) -> None:
    """把一个被试的 --verify 结果写成 xds_dataset_check.csv 的一行（同名被试覆盖）。"""
    import csv

    rows: list[dict] = []
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as fh:
            rows = [
                r
                for r in csv.DictReader(fh)
                if r.get("subject") != str(record["subject"])
            ]

    mat_shapes = ";".join(
        f"{m['file']}=({','.join(str(x) for x in m['eeg_data_shape'])})"
        for m in record["mat_files"]
    )
    events_per_run = ";".join(
        f"s{r['session']}/{r['run']}={r['n_events']}" for r in record["runs"]
    )
    cal = next(r for r in record["runs"] if r["run"] == "0calibration")
    fb = next(r for r in record["runs"] if r["run"] == "1feedback")
    row = {
        "subject": record["subject"],
        "verified": record["verified"],
        "n_sessions": len({r["session"] for r in record["runs"]}),
        "session_keys": "|".join(sorted({r["session"] for r in record["runs"]})),
        "n_runs": len(record["runs"]),
        "run_keys": "|".join(sorted({r["run"] for r in record["runs"]})),
        "mat_shapes": mat_shapes,
        "events_per_run": events_per_run,
        "per_class_cal": ",".join(f"{k}={v}" for k, v in cal["per_class"].items()),
        "per_class_fb": ",".join(f"{k}={v}" for k, v in fb["per_class"].items()),
        "total_bytes": payload["total_bytes"],
        "load_seconds": record["load_seconds"],
        "network_attempts": len(record["network_attempts"]),
        "moabb": payload["moabb_version"],
        "mne": payload["mne_version"],
        "python": payload["python"],
    }
    rows.append({k: str(v) for k, v in row.items()})
    rows.sort(key=lambda r: int(r["subject"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, required=True, help="被试号 1-15")
    parser.add_argument("--src-root", default=str(DEFAULT_SRC_ROOT),
                        help="snapshot_download 落盘根目录（含 MI4/sub-NN/）")
    parser.add_argument("--mirror-root", default=None,
                        help="MNE_DATASETS_WANG2025_PATH；不给则读环境变量")
    parser.add_argument("--verify", action="store_true",
                        help="摆放后读 .mat + 零网络跑 get_data 做断言")
    parser.add_argument("--verify-out", default=str(DEFAULT_VERIFY_OUT),
                        help="--verify 的逐被试 JSON 落盘目录（仓库外）")
    parser.add_argument("--check-csv", default=None,
                        help="把 --verify 结果写成 xds_dataset_check.csv 的一行；"
                             "默认不写文件，15 人全过后再落到 results/")
    args = parser.parse_args()

    if args.mirror_root is not None:
        os.environ["MNE_DATASETS_WANG2025_PATH"] = str(Path(args.mirror_root))
    mirror_env = os.environ.get("MNE_DATASETS_WANG2025_PATH")
    if not mirror_env:
        print("ERROR: 未设置 MNE_DATASETS_WANG2025_PATH，也未给 --mirror-root",
              file=sys.stderr)
        sys.exit(2)
    # mne 的 _get_path 要求配置目录已存在，否则抛 FileNotFoundError
    # （报文写的是 MNE_DATA，有误导）；目标根由本脚本创建。
    Path(mirror_env).mkdir(parents=True, exist_ok=True)

    for name in ("_normalize_destination", "_sanitize_path"):
        if not callable(getattr(dl, name, None)):
            fail(None, f"moabb.datasets.download.{name} 存在且可调用", True, False)

    ds = Wang2025()
    if args.subject not in ds.subject_list:
        fail(args.subject, "被试号在 Wang2025.subject_list 内",
             f"1-{max(ds.subject_list)}", args.subject)

    cap01 = capture_urls(ds, 1)
    cap = capture_urls(ds, args.subject)
    if len(cap01) != 4 or len(cap) != 4:
        fail(args.subject, "data_path 返回 4 个文件", "4 / 4",
             f"{len(cap01)} / {len(cap)}")

    signs = {e["sign"] for e in cap01 + cap}
    if signs != {ds.code}:
        fail(args.subject, "data_dl 的 sign", {ds.code}, signs)
    for entry in cap01 + cap:
        if entry["fname"] is not None:
            fail(args.subject, "data_dl 的 fname", None, entry["fname"])
        if entry["force_update"]:
            fail(args.subject, "data_dl 的 force_update", False, entry["force_update"])

    sign = ds.code
    base = Path(dl.get_dataset_path(sign, cap[0]["path"]))
    root = base / f"MNE-{sign.lower()}-data"
    if Path(mirror_env).resolve() != base.resolve():
        fail(args.subject, "get_dataset_path 返回值",
             Path(mirror_env).as_posix(), base.as_posix())

    dest01 = dl._sanitize_path(dl._normalize_destination(cap01[0]["url"], root))
    try:
        rel01 = dest01.relative_to(root).as_posix()
    except ValueError:
        fail(1, "sub-01 目标路径在 root 之下", True, dest01.as_posix())
    if rel01 != EXPECTED_REL_SUB01:
        fail(1, "sub-01 相对路径（实测值）", EXPECTED_REL_SUB01, rel01)

    got_names = sorted(Path(e["url"]).name for e in cap)
    if got_names != sorted(EXPECTED_RUN_FILES):
        fail(args.subject, "4 个文件名", sorted(EXPECTED_RUN_FILES), got_names)

    src_root = Path(args.src_root)
    files: list[dict] = []
    t0 = time.time()
    for entry in cap:
        url = entry["url"]
        if URL_MARKER not in url:
            fail(args.subject, f"URL 含 {URL_MARKER}", True, url)
        if f"sub-{args.subject:02d}" not in url:
            fail(args.subject, "URL 含被试目录", f"sub-{args.subject:02d}", url)
        up_rel = url.split(URL_MARKER, 1)[1]
        src = src_root / up_rel
        dest = dl._sanitize_path(dl._normalize_destination(url, root))
        if not src.is_file():
            fail(args.subject, f"源文件存在 {up_rel}", True, src.as_posix())
        src_bytes = src.stat().st_size
        if dest.exists():
            if not dest.is_file():
                fail(args.subject, "目标是文件", "目录", dest.as_posix())
            if dest.stat().st_size != src_bytes:
                fail(args.subject, f"目标大小一致 {dest.name}", src_bytes,
                     dest.stat().st_size)
            action = "skip"
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(str(src), str(dest))
                action = "hardlink"
            except OSError as exc:
                shutil.copy2(str(src), str(dest))
                action = "copy"
                print(
                    f"!! 硬链接失败（{exc}），已改为复制 {dest.name}："
                    f"源与目标各占一份盘，共约 {2 * src_bytes / 1e6:.0f} MB",
                    file=sys.stderr,
                )
        files.append(
            {
                "name": dest.name,
                "url": url,
                "src": src.as_posix(),
                "dest": dest.as_posix(),
                "rel_dest": dest.relative_to(root).as_posix(),
                "bytes": int(src_bytes),
                "action": action,
            }
        )
    place_s = round(time.time() - t0, 1)

    payload = {
        "subject": args.subject,
        "generated": date.today().isoformat(),
        "moabb_version": moabb.__version__,
        "mne_version": mne.__version__,
        "python": sys.version.split()[0],
        "sign": sign,
        "mirror_root": root.as_posix(),
        "src_root": src_root.as_posix(),
        "sub01_rel_check": rel01,
        "files": files,
        "total_bytes": int(sum(f["bytes"] for f in files)),
        "place_seconds": place_s,
        "network_attempts": NETWORK_ATTEMPTS,
    }

    if args.verify:
        payload["verify"] = verify(args.subject, ds, files, Path(args.verify_out))
        if args.check_csv:
            update_check_csv(Path(args.check_csv), payload["verify"], payload)

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    actions = "/".join(sorted({f["action"] for f in files}))
    print(
        f"\nsub-{args.subject:02d}：{len(files)} 个文件（{actions}），"
        f"合计 {payload['total_bytes']:,} 字节，摆放 {place_s} s，"
        f"网络请求 {len(NETWORK_ATTEMPTS)} 次"
    )


if __name__ == "__main__":
    main()
