"""W3-0：先看一眼"协方差矩阵"长什么样，以及四类之间隔多远。

这一步不训练任何模型，只做一件事：
    把每个试次的 22 通道信号压缩成一个 22×22 的协方差矩阵，
    再对每一类求一个"平均矩阵"，最后算这四个平均矩阵两两之间的
    黎曼距离。

如果黎曼距离真的能描述"两类像不像"，那么这个 4×4 距离矩阵的
结构应该和 W2 的混淆矩阵对得上——这是进 MDM 之前的一次预检。

用法：
    python w3_0_peek.py            # 被试 1，只取训练 session
"""

from pathlib import Path

import mne
import moabb
import numpy as np
from pyriemann.estimation import Covariances

# pyriemann 0.12 起，utils.distance / utils.mean 已标记废弃（0.14 移除），
# 新位置是 geometry.distance / geometry.mean。两个位置都试一下，兼容新旧版本。
try:
    from pyriemann.geometry.distance import distance_riemann
    from pyriemann.geometry.mean import mean_covariance
except ImportError:  # 老版本 pyriemann
    from pyriemann.utils.distance import distance_riemann
    from pyriemann.utils.mean import mean_covariance

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

mne.set_log_level("ERROR")
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE.parent.parent / "data"
CLASSES = ["feet", "left_hand", "right_hand", "tongue"]


def main():
    moabb.set_download_dir(str(DATA_DIR))
    paradigm = MotorImagery(fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0)
    X, y, meta = paradigm.get_data(dataset=BNCI2014_001(), subjects=[1])

    tr = (meta["session"] == "0train").to_numpy()
    X_tr, y_tr = X[tr], y[tr]
    print(f"只取训练 session：X {X_tr.shape}，每类 "
          + "、".join(f"{c} {int((y_tr == c).sum())}" for c in CLASSES))

    # 每个试次 -> 一个 22x22 协方差矩阵
    covs = Covariances(estimator="lwf").fit_transform(X_tr)
    print(f"协方差张量形状：{covs.shape}  (试次, 通道, 通道)")

    # 每类的黎曼均值
    centers = {}
    for cls in CLASSES:
        centers[cls] = mean_covariance(covs[y_tr == cls], metric="riemann")

    # 四个中心两两之间的距离
    print("\n四类中心的黎曼距离（数字越小 = 两类越像）：")
    print("            " + "".join(f"{c:>12s}" for c in CLASSES))
    dist = np.zeros((4, 4))
    for i, a in enumerate(CLASSES):
        row = f"{a:11s} "
        for j, b in enumerate(CLASSES):
            dist[i, j] = distance_riemann(centers[a], centers[b])
            row += f"{dist[i, j]:12.3f}"
        print(row)

    # 找最近的一对
    best = None
    for i in range(4):
        for j in range(i + 1, 4):
            if best is None or dist[i, j] < best[2]:
                best = (CLASSES[i], CLASSES[j], dist[i, j])
    print(f"\n最像的一对：{best[0]} vs {best[1]}，距离 {best[2]:.3f}")

    # 类内离散度：同类的矩阵彼此离多远（相对于类间距离）
    print("\n类内平均距离（同一类里试次之间有多散）：")
    for cls in CLASSES:
        m = y_tr == cls
        sub = covs[m]
        d = [distance_riemann(sub[i], centers[cls]) for i in range(0, len(sub), 6)]
        print(f"  {cls:11s} {np.mean(d):8.3f}")

    print("\n对照 W2 的混淆矩阵：W2 里最大的一处错误是 feet -> tongue（29%）。")
    print("上面这张表里 feet 和 tongue 的距离，是不是最小或次小？")


if __name__ == "__main__":
    main()

