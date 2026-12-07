import json
import math
import sys

import cv2
import numpy as np

sys.path.insert(0, r"E:\arm\scripts")
from plane_fit import So101FK, _axis_angle, _rpy

records = json.loads(open(r"E:\arm\outputs\calib\wrist_poses_20261117_195443.json", encoding="utf-8").read())
K = np.array([[477.8309, 0, 330.6397], [0, 465.9547, 183.2877], [0, 0, 1]], np.float64)
D = np.array([0.5846, 0.1833, 0, 0, 0], np.float64)
s = 0.060
obj = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float64)
fk = So101FK()


def fk_to(chain, ang):
    m = np.eye(4)
    for name in chain:
        jd = fk.joints[name]
        t = np.eye(4); t[:3, 3] = jd["xyz"]; t[:3, :3] = _rpy(*jd["rpy"])
        m = m @ t
        if jd["type"] == "revolute":
            m = m @ _axis_angle(jd["axis"], math.radians(float(ang.get(name, 0.0))))
    return m


table = lambda x, y: -0.0523 * x + 0.0378 * y - 0.0140
for label, chain in [("gripper_frame", ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper_frame_joint"]),
                     ("gripper_link", ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"])]:
    Rg, tg, Rt, tt = [], [], [], []
    for r in records:
        T = fk_to(chain, r["joints"])
        corners = np.array(r["corners"], np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        R, _ = cv2.Rodrigues(rvec)
        Rg.append(T[:3, :3]); tg.append(T[:3, 3].reshape(3, 1))
        Rt.append(R); tt.append(tvec.reshape(3, 1))
    for name, method in [("tsai", cv2.CALIB_HAND_EYE_TSAI), ("park", cv2.CALIB_HAND_EYE_PARK),
                         ("horaud", cv2.CALIB_HAND_EYE_HORAUD)]:
        try:
            R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=method)
        except cv2.error as e:
            print(label, name, "fail", e); continue
        X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel()
        pts = []
        for r in records:
            T = fk_to(chain, r["joints"])
            ok, rvec, tvec = cv2.solvePnP(obj, np.array(r["corners"], np.float64), K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            Rm, _ = cv2.Rodrigues(rvec)
            M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = tvec.ravel()
            pts.append((T @ X @ M)[:3, 3])
        pts = np.array(pts); m = pts.mean(axis=0)
        print("%-13s %-7s spread=%5.2fmm z_err=%7.1fmm X_t=%s" %
              (label, name, np.linalg.norm(pts.std(axis=0)) * 1000,
               (m[2] - table(m[0], m[1])) * 1000, np.round(X[:3, 3], 4)))
