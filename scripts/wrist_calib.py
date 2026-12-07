"""腕部相机手眼标定：固定桌面 ArUco(60mm)，多姿态采集 + PnP + calibrateHandEye。

用法:
    python wrist_calib.py            # 采集并求解
    python wrist_calib.py --dry      # 只打印姿态计划，不动机械臂
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests

from plane_fit import So101FK, _axis_angle, _rpy, CHAIN

BASE = "http://127.0.0.1:8765"
OUT = Path(r"E:\arm\outputs\calib")
OUT.mkdir(parents=True, exist_ok=True)
MARKER_M = 0.060
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def fk_matrix(fk: So101FK, angles_deg: dict[str, float]) -> np.ndarray:
    """与 So101FK.tip 同一链，但返回 4x4（gripper_frame_link 位姿）。"""
    m = np.eye(4)
    for name in CHAIN:
        jd = fk.joints[name]
        t = np.eye(4)
        t[:3, 3] = jd["xyz"]
        t[:3, :3] = _rpy(*jd["rpy"])
        m = m @ t
        if jd["type"] == "revolute":
            m = m @ _axis_angle(jd["axis"], math.radians(float(angles_deg.get(name, 0.0))))
    return m


def state() -> dict:
    return requests.get(f"{BASE}/api/state", timeout=5).json()


def send_targets(joints: dict[str, float], timeout: float = 6.0) -> bool:
    requests.post(f"{BASE}/api/target", json={"joints": joints}, timeout=5)
    t0 = time.time()
    stable = 0
    while time.time() - t0 < timeout:
        s = state()
        pres = s["present"]
        err = max(abs(float(pres[k]) - float(v)) for k, v in joints.items())
        if err < 3.0:
            stable += 1
            if stable >= 2:
                return True
        else:
            stable = 0
        time.sleep(0.2)
    return False


def grab() -> np.ndarray | None:
    for _ in range(3):
        r = requests.get(f"{BASE}/frame", timeout=5)
        if r.status_code == 200 and len(r.content) > 1000:
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return img
        time.sleep(0.15)
    return None


def detect_marker(img: np.ndarray):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 贴边时白边被裁掉，检测器会失败：补一圈白边当 quiet zone，再减回坐标
    pad = 40
    padded = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    det = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        cv2.aruco.DetectorParameters(),
    )
    c, ids, _ = det.detectMarkers(padded)
    if ids is not None and 0 in ids.flatten().tolist():
        i = ids.flatten().tolist().index(0)
        return c[i].reshape(-1, 2).astype(np.float64) - pad
    # 退化时用 CLAHE + 2x
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(padded)
    up = cv2.resize(clahe, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    c, ids, _ = det.detectMarkers(up)
    if ids is not None and 0 in ids.flatten().tolist():
        i = ids.flatten().tolist().index(0)
        return c[i].reshape(-1, 2).astype(np.float64) / 2.0 - pad
    return None


def pnp(corners: np.ndarray, fx: float, w: int, h: int):
    s = MARKER_M
    obj = np.array([
        [-s / 2, s / 2, 0], [s / 2, s / 2, 0],
        [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0],
    ], dtype=np.float64)
    K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.reshape(3), K, obj


def handeye(records, fx):
    """返回 T_tip_cam、位姿一致性误差、单帧 PnP 误差。"""
    Rg, tg, Rt, tt, obj_pts = [], [], [], [], None
    proj_err = []
    for rec in records:
        T = np.array(rec["T_tip"], dtype=np.float64)
        corners = np.array(rec["corners"], dtype=np.float64)
        w, h = rec["size"]
        sol = pnp(corners, fx, w, h)
        if sol is None:
            continue
        R, t, K, obj = sol
        Rg.append(T[:3, :3])
        tg.append(T[:3, 3].reshape(3, 1))
        Rt.append(R)
        tt.append(t.reshape(3, 1))
        obj_pts = obj
        img_pts, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t.reshape(3, 1), K, None)
        proj_err.append(float(np.sqrt(np.mean((img_pts.reshape(-1, 2) - corners) ** 2))))
    if len(Rg) < 5:
        return None
    results = {}
    for name, method in [
        ("tsai", cv2.CALIB_HAND_EYE_TSAI),
        ("park", cv2.CALIB_HAND_EYE_PARK),
        ("horaud", cv2.CALIB_HAND_EYE_HORAUD),
        ("andreff", cv2.CALIB_HAND_EYE_ANDREFF),
    ]:
        try:
            R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=method)
        except cv2.error:
            continue
        X = np.eye(4)
        X[:3, :3] = R
        X[:3, 3] = t.reshape(3)
        pts = []
        for rec in records:
            T = np.array(rec["T_tip"], dtype=np.float64)
            Tb = T @ X
            sol = pnp(np.array(rec["corners"], dtype=np.float64), fx, *rec["size"])
            if sol is None:
                continue
            Rm, tm, _, _ = sol
            M = np.eye(4)
            M[:3, :3] = Rm
            M[:3, 3] = tm
            Tm = Tb @ M
            pts.append(Tm[:3, 3])
        pts = np.array(pts)
        results[name] = {
            "X": X,
            "spread_mm": float(np.linalg.norm(pts.std(axis=0)) * 1000),
            "spread_xyz_mm": (pts.std(axis=0) * 1000).round(1).tolist(),
            "mean_xyz_m": pts.mean(axis=0).round(4).tolist(),
        }
    return results, float(np.mean(proj_err)) if proj_err else 999.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--speed", type=float, default=15.0)
    args = ap.parse_args()

    s = state()
    p0 = {k: float(s["present"][k]) for k in JOINTS[:5]}
    p0["gripper"] = float(s["present"]["gripper"])
    print("base pose:", {k: round(v, 2) for k, v in p0.items()})

    deltas = [
        (0, 0, 0, 0, 0),
        (-4, 0, 0, 0, 0),
        (4, 0, 0, 0, 0),
        (-8, 0, 0, 0, 0),
        (8, 0, 0, 0, 0),
        (0, 4, 0, 0, 0),
        (0, -4, 0, 0, 0),
        (0, 0, -5, 0, 0),
        (0, 0, 5, 0, 0),
        (0, 0, 0, -6, 0),
        (0, 0, 0, 6, 0),
        (0, 0, 0, 0, 30),
        (0, 0, 0, 0, -30),
        (-6, 4, 0, 4, 0),
    ]
    plan = []
    for dp, dl, de, dw, dr in deltas:
        plan.append({
            "shoulder_pan": p0["shoulder_pan"] + dp,
            "shoulder_lift": p0["shoulder_lift"] + dl,
            "elbow_flex": p0["elbow_flex"] + de,
            "wrist_flex": p0["wrist_flex"] + dw,
            "wrist_roll": p0["wrist_roll"] + dr,
            "gripper": p0["gripper"],
        })
    for i, q in enumerate(plan):
        print(i, {k: round(v, 1) for k, v in q.items()})
    if args.dry:
        return

    requests.post(f"{BASE}/api/config", json={"speed": args.speed}, timeout=5)
    fk = So101FK()
    records = []
    t_start = time.time()
    for i, q in enumerate(plan):
        ok = send_targets(q, timeout=6)
        if not ok:
            print(f"[{i}] 未完全收敛，按实际角度记录")
        time.sleep(0.3)
        img = grab()
        if img is None:
            print(f"[{i}] 抓帧失败")
            continue
        h, w = img.shape[:2]
        corners = detect_marker(img)
        if corners is None:
            print(f"[{i}] 未检出 marker，跳过")
            continue
        st = state()
        ang = {k: float(st["present"][k]) for k in CHAIN if k != "gripper_frame_joint"}
        T = fk_matrix(fk, ang)
        records.append({
            "i": i,
            "joints": {k: round(float(st["present"][k]), 3) for k in JOINTS},
            "T_tip": T.round(6).tolist(),
            "corners": corners.round(3).tolist(),
            "size": [w, h],
            "marker_center_px": corners.mean(axis=0).round(1).tolist(),
        })
        print(f"[{i}] ok center={records[-1]['marker_center_px']}")

    # 回安全基准位
    send_targets({k: p0[k] for k in JOINTS}, timeout=8)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_path = OUT / f"wrist_poses_{stamp}.json"
    raw_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"采集 {len(records)} 帧 -> {raw_path}")

    if len(records) < 5:
        print("有效姿态不足，未求解")
        return

    best = None
    print("fx sweep:")
    for fx in [500, 550, 600, 650, 700, 750, 800, 850, 900]:
        out = handeye(records, fx)
        if not out:
            continue
        res, proj = out
        if not res:
            continue
        for name, r in res.items():
            spread = r["spread_mm"]
            if best is None or spread < best[0]:
                best = (spread, fx, name, r, proj)
            print(f"  fx={fx} {name:7s} spread={spread:6.2f}mm  pnp={proj:.2f}px")
    if best is None:
        print("手眼求解失败")
        return
    spread, fx, name, r, proj = best
    X = r["X"]
    print(f"\nBEST fx={fx} method={name} spread={spread:.2f}mm pnp={proj:.2f}px")
    print("T_tip_cam=\n", np.round(X, 4))
    print("marker in base (mean xyz m):", r["mean_xyz_m"])

    result = {
        "stamp": stamp,
        "marker_m": MARKER_M,
        "fx": fx,
        "method": name,
        "spread_mm": spread,
        "spread_xyz_mm": r["spread_xyz_mm"],
        "pnp_reproj_px": proj,
        "T_tip_cam": X.round(6).tolist(),
        "marker_base_mean": r["mean_xyz_m"],
        "n_poses": len(records),
        "raw": str(raw_path),
    }
    res_path = OUT / f"wrist_handeye_{stamp}.json"
    res_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", res_path, f"elapsed={time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
