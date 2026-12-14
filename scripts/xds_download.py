"""XDS 下载：按被试把 Wang2025 的 MI4/sub-NN 拉到仓库外的源目录（snapshot_download 布局）。

只下载，不摆放、不校验：摆放与断言由 scripts/xds_place_subject.py 负责。
边下边验的调用顺序（每一步都看退出码，任一不过即停，不跳过继续下）：
    python scripts/xds_download.py --subject N
    python scripts/xds_place_subject.py --subject N --verify --check-csv <仓库外 csv>

网络前提（本机当前状态）：SakuraCat 增强模式（TUN）；规则模式与全局模式都不通。
源目录默认 %TEMP%/xds-smoke/data，原始数据不进 git。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_SRC_ROOT = Path(os.environ.get("TEMP", ".")) / "xds-smoke" / "data"
EXPECTED_FILES = (
    "s1_calibration.mat",
    "s1_feedback.mat",
    "s2_calibration.mat",
    "s2_feedback.mat",
)


def fail(subject, assertion: str, expected, actual) -> None:
    """失败即停：报出被试号、断言名、期望值与实际值。"""
    who = f"sub-{subject:02d}" if isinstance(subject, int) else "全局"
    print(f"FAIL {who} | {assertion} | 期望 {expected} | 实际 {actual}", file=sys.stderr)
    sys.exit(2)


def repo_id_from_base_url(url: str) -> str:
    """从加载器写死的上游 URL 里取 repo id，不另写一份。"""
    marker = "/datasets/"
    if marker not in url or "/resolve/" not in url:
        fail(None, "上游 URL 含 /datasets/ 与 /resolve/", True, url)
    return url.split(marker, 1)[1].split("/resolve/", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, required=True, help="被试号 1-15")
    parser.add_argument("--src-root", default=str(DEFAULT_SRC_ROOT),
                        help="snapshot_download 落盘根目录（含 MI4/sub-NN/）")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    from moabb.datasets.wang2025 import WANG2025_BASE_URL

    if not 1 <= args.subject <= 15:
        fail(args.subject, "被试号在 1-15 内", "1-15", args.subject)

    repo_id = repo_id_from_base_url(WANG2025_BASE_URL)
    src_root = Path(args.src_root)
    src_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    try:
        local_dir = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=[f"MI4/sub-{args.subject:02d}/*"],
            local_dir=str(src_root),
        )
    except Exception as exc:  # noqa: BLE001
        fail(args.subject, "snapshot_download 成功", "无异常",
             f"{type(exc).__name__}: {exc}")
    seconds = time.time() - t0

    sub_dir = src_root / "MI4" / f"sub-{args.subject:02d}"
    files = sorted(p.name for p in sub_dir.glob("*.mat"))
    if files != sorted(EXPECTED_FILES):
        fail(args.subject, "落盘的 4 个 .mat", sorted(EXPECTED_FILES), files)
    total = sum(p.stat().st_size for p in sub_dir.glob("*.mat"))

    payload = {
        "subject": args.subject,
        "repo_id": repo_id,
        "local_dir": Path(local_dir).as_posix(),
        "files": files,
        "total_bytes": int(total),
        "seconds": round(seconds, 1),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(
        f"sub-{args.subject:02d}：{len(files)} 个文件，"
        f"合计 {payload['total_bytes']:,} 字节，用时 {payload['seconds']} s"
    )


if __name__ == "__main__":
    main()
