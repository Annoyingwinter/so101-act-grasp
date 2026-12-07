"""SO-101 末端位置 / 平面拟合

用官方 so101_new_calib.urdf 做正运动学（纯 numpy，不需要 placo），
把关节角换算成 gripper_frame_link 在 base_link 坐标系里的位置，
再对一串"末端贴着桌面"的采样点拟合平面。

用法：
    python plane_fit.py pose --pan 4.4 --lift -62 --elbow 90 --flex 60 --roll -1
    python plane_fit.py fit  E:\arm\outputs\plane\poses_xxx.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import xml.etree.ElementTree as ET

URDF_PATH = Path(r"E:\arm\models\so101_new_calib.urdf")
CHAIN = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper_frame_joint",
]
MOTOR_KEYS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def _rpy(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], float)
    return rz @ ry @ rx


def _axis_angle(axis, ang):
    a = np.array(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-9 or abs(ang) < 1e-12:
        return np.eye(4)
    a = a / n
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], float)
    r = np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)
    t = np.eye(4)
    t[:3, :3] = r
    return t


class So101FK:
    def __init__(self, path: Path = URDF_PATH):
        root = ET.parse(str(path)).getroot()
        self.joints = {}
        for j in root.findall("joint"):
            name = j.get("name")
            if name not in CHAIN:
                continue
            origin = j.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0").split() if origin is not None else [0, 0, 0])]
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0").split() if origin is not None else [0, 0, 0])]
            axis = j.find("axis")
            ax = [float(v) for v in (axis.get("xyz", "0 0 0").split() if axis is not None else [0, 0, 0])]
            self.joints[name] = {"xyz": xyz, "rpy": rpy, "axis": ax, "type": j.get("type")}

    def tip(self, angles_deg: dict[str, float]) -> np.ndarray:
        m = np.eye(4)
        for name in CHAIN:
            jd = self.joints[name]
            t = np.eye(4)
            t[:3, 3] = jd["xyz"]
            t[:3, :3] = _rpy(*jd["rpy"])
            m = m @ t
            if jd["type"] == "revolute":
                ang = math.radians(float(angles_deg.get(name, 0.0)))
                m = m @ _axis_angle(jd["axis"], ang)
        return m[:3, 3]


def _fit(points: np.ndarray):
    """最小二乘平面 z = a*x + b*y + c，带两轮离群点剔除。"""
    pts = points.copy()
    for _ in range(3):
        a = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
        coef, *_ = np.linalg.lstsq(a, pts[:, 2], rcond=None)
        resid = pts[:, 2] - a @ coef
        mad = np.median(np.abs(resid - np.median(resid)))
        keep = np.abs(resid - np.median(resid)) <= max(3 * mad, 0.002)
        if keep.sum() < max(6, int(0.7 * len(pts))):
            break
        pts = pts[keep]
    a = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
    coef, *_ = np.linalg.lstsq(a, pts[:, 2], rcond=None)
    resid = pts[:, 2] - a @ coef
    rms = float(np.sqrt(np.mean(resid**2)))
    # 一般平面法向（SVD），用来核对"是否水平"
    centroid = pts.mean(axis=0)
    u, s, vt = np.linalg.svd(pts - centroid)
    normal = vt[-1]
    if normal[2] < 0:
        normal = -normal
    tilt = math.degrees(math.acos(min(1.0, abs(normal[2]) / np.linalg.norm(normal))))
    return coef, rms, normal, tilt, len(pts), pts


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pose")
    for k in MOTOR_KEYS:
        p.add_argument("--" + k.replace("_", ""), type=float, default=0.0)
    f = sub.add_parser("fit")
    f.add_argument("csv")
    args = ap.parse_args()
    fk = So101FK()

    if args.cmd == "pose":
        ang = {
            "shoulder_pan": args.shoulderpan,
            "shoulder_lift": args.shoulderlift,
            "elbow_flex": args.elbowflex,
            "wrist_flex": args.wristflex,
            "wrist_roll": args.wristroll,
        }
        t = fk.tip(ang)
        print("tip base_link  x=%.4f  y=%.4f  z=%.4f m" % (t[0], t[1], t[2]))
        return

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig")))
    pts = []
    for r in rows:
        ang = {k: float(r[k]) for k in MOTOR_KEYS}
        pts.append(fk.tip(ang))
    pts = np.array(pts)
    coef, rms, normal, tilt, n, kept = _fit(pts)
    print(f"samples {len(rows)}  inliers {n}")
    print(f"plane z = {coef[0]:+.4f}*x {coef[1]:+.4f}*y {coef[2]:+.4f}   (m)")
    print(f"tilt {tilt:.2f} deg   rms {rms*1000:.1f} mm")
    print(f"normal {normal.round(4)}")
    print(f"x range {kept[:,0].min():.3f}..{kept[:,0].max():.3f}  y {kept[:,1].min():.3f}..{kept[:,1].max():.3f}  z {kept[:,2].min():.3f}..{kept[:,2].max():.3f}")


if __name__ == "__main__":
    main()
