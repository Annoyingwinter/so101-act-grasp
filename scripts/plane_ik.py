"""SO-101 位置逆解（不依赖 placo）

用 plane_fit.py 里的 URDF 正运动学，对 (pan, lift, elbow, wrist_flex) 做阻尼最小二乘，
把末端 gripper_frame_link 送到指定点。wrist_roll 不影响末端位置，保持原值。

用法（只算不动）：
    python plane_ik.py --x 0.12 --y 0.05
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

sys.path.insert(0, r"E:\arm\scripts")
from plane_fit import So101FK

LIMITS = {
    "shoulder_pan": (-112.8, 112.8),
    "shoulder_lift": (-100.6, 100.6),
    "elbow_flex": (-93.9, 93.9),
    "wrist_flex": (-99.1, 99.1),
}
KEYS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
A, B, C = -0.0523, 0.0378, -0.0140   # 拟合的桌面：z = A*x + B*y + C


def plane_z(x, y):
    return A * x + B * y + C


def solve(fk: So101FK, target, seed, roll=-1.0, iters=300):
    q = np.array([seed[k] for k in KEYS], float)
    # 先用 pan 指向目标方位（base 系 x 前、y 左）
    q[0] = math.degrees(math.atan2(target[1], target[0]))
    seed_q = q.copy()

    def tip(qv):
        ang = {k: float(qv[i]) for i, k in enumerate(KEYS)}
        ang["wrist_roll"] = roll
        return fk.tip(ang)

    lam = 0.05
    best = tip(q)
    best_err = float(np.linalg.norm(target - best))
    best_q = q.copy()
    for _ in range(iters):
        p = tip(q)
        e = target - p
        err = float(np.linalg.norm(e))
        if err < 0.0005:
            break
        # 数值雅可比：3x4，单位是 m/deg
        j = np.zeros((3, 4))
        for k in range(4):
            dq = np.zeros(4)
            dq[k] = 0.5
            j[:, k] = (tip(q + dq) - tip(q - dq)) / 1.0
        # Levenberg–Marquardt（4 自由度解 3 维位置，阻尼按 JᵀJ 量级缩放）
        jjt = j.T @ j
        scale = float(np.trace(jjt)) / 4.0
        a = jjt + (lam * scale + 1e-12) * np.eye(4)
        dq = np.linalg.solve(a, j.T @ e) - 0.002 * (q - seed_q)
        step = float(np.linalg.norm(dq))
        if step > 5.0:
            dq *= 5.0 / step
        q_try = q + dq
        for i, k in enumerate(KEYS):
            lo, hi = LIMITS[k]
            q_try[i] = min(hi, max(lo, q_try[i]))
        err_try = float(np.linalg.norm(target - tip(q_try)))
        if err_try < err:
            q = q_try
            lam = max(0.01, lam * 0.7)
            if err_try < best_err:
                best_err, best_q = err_try, q.copy()
        else:
            lam = min(2.0, lam * 2.0)
    return {k: float(best_q[i]) for i, k in enumerate(KEYS)}, best_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, required=True)
    ap.add_argument("--y", type=float, required=True)
    ap.add_argument("--seed", default="0,0,0,0")
    ap.add_argument("--roll", type=float, default=-1.0)
    args = ap.parse_args()
    seed = {k: float(v) for k, v in zip(KEYS, args.seed.split(","))}
    target = np.array([args.x, args.y, plane_z(args.x, args.y)])
    fk = So101FK()
    q, err = solve(fk, target, seed, roll=args.roll)
    print("target  %.4f %.4f %.4f m" % tuple(target))
    print("joints  " + "  ".join(f"{k}={q[k]:.2f}" for k in KEYS))
    print("residual %.2f mm" % (err * 1000))


if __name__ == "__main__":
    main()
