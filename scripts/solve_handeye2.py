import json
import sys

import cv2
import numpy as np

sys.path.insert(0, r"E:\arm\scripts")

records = json.loads(open(r"E:\arm\outputs\calib\wrist_poses_20261117_195443.json", encoding="utf-8").read())
K = np.array([[477.8309, 0, 330.6397], [0, 465.9547, 183.2877], [0, 0, 1]], np.float64)
D = np.array([0.5846, 0.1833, 0, 0, 0], np.float64)
s = 0.060
obj = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float64)

Rg, tg, Rt, tt = [], [], [], []
proj = []
for r in records:
    corners = np.array(r["corners"], np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    R, _ = cv2.Rodrigues(rvec)
    T = np.array(r["T_tip"], np.float64)
    Rg.append(T[:3, :3]); tg.append(T[:3, 3].reshape(3, 1))
    Rt.append(R); tt.append(tvec.reshape(3, 1))
    ip, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    proj.append(float(np.sqrt(np.mean((ip.reshape(-1, 2) - corners) ** 2))))
print("pnp reproj", round(np.mean(proj), 2), "px")

table = lambda x, y: -0.0523 * x + 0.0378 * y - 0.0140
for name, method in [("tsai", cv2.CALIB_HAND_EYE_TSAI), ("park", cv2.CALIB_HAND_EYE_PARK),
                     ("horaud", cv2.CALIB_HAND_EYE_HORAUD), ("andreff", cv2.CALIB_HAND_EYE_ANDREFF)]:
    R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=method)
    X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel()
    pts = []
    for r in records:
        T = np.array(r["T_tip"], np.float64)
        corners = np.array(r["corners"], np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        Rm, _ = cv2.Rodrigues(rvec)
        M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = tvec.ravel()
        pts.append((T @ X @ M)[:3, 3])
    pts = np.array(pts)
    m = pts.mean(axis=0)
    print("%-7s spread=%5.2fmm xyz=%s z_err=%6.1fmm" %
          (name, np.linalg.norm(pts.std(axis=0)) * 1000,
           (pts.std(axis=0) * 1000).round(1).tolist(), (m[2] - table(m[0], m[1])) * 1000))
    print("X=\n", np.round(X, 4))
