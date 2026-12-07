"""用腕部相机 + 手眼标定定位桌面物体（黑环 / 灰圆柱）。"""
import json
import sys

import cv2
import numpy as np
import requests

sys.path.insert(0, r"E:\arm\scripts")
from plane_fit import So101FK
import wrist_calib as wc

BASE = "http://127.0.0.1:8765"
CAL = json.loads(open(r"E:\arm\outputs\calib\wrist_handeye_20261117_201144.json", encoding="utf-8").read())
X = np.array(CAL["T_tip_cam"], np.float64)
FX = CAL["fx"]
CX, CY = 320.0, 240.0
PLANE = ( -0.0523, 0.0378, -0.0140 )


def camera_pose():
    s = requests.get(f"{BASE}/api/state", timeout=5).json()
    ang = {k: float(s["present"][k]) for k in
           ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]}
    Tt = wc.fk_matrix(So101FK(), ang)
    Tb = Tt @ X
    return Tb, ang, s


def backproject(Tb, u, v):
    d = np.array([(u - CX) / FX, (v - CY) / FX, 1.0])
    d = Tb[:3, :3] @ d
    o = Tb[:3, 3]
    a, b, c = PLANE
    denom = d[2] - a * d[0] - b * d[1]
    t = (a * o[0] + b * o[1] + c - o[2]) / denom
    return o + t * d


def find_ring(gray):
    mask = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 3000:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        if 60 < r < 200:
            if best is None or area > best[0]:
                best = (area, x, y, r)
    return best[1:] if best else None


def find_cylinder(bgr, gray):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # 低饱和、亮度中等的灰色圆盘
    mask = cv2.inRange(hsv, (0, 0, 110), (180, 55, 205))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 3000:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        circ = 4 * np.pi * area / (cv2.arcLength(c, True) ** 2 + 1e-9)
        if 40 < r < 180 and circ > 0.7:
            if best is None or area > best[0]:
                best = (area, x, y, r)
    return best[1:] if best else None


def main():
    Tb, ang, s = camera_pose()
    img = cv2.imdecode(np.frombuffer(requests.get(f"{BASE}/frame", timeout=5).content, np.uint8), 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print("joints", {k: round(v, 2) for k, v in ang.items()})
    print("cam_in_base", Tb[:3, 3].round(4).tolist())

    ring = find_ring(gray)
    cyl = find_cylinder(img, gray)
    out = img.copy()
    results = {}
    for name, det, color in [("ring", ring, (0, 0, 255)), ("cylinder", cyl, (0, 255, 0))]:
        if det is None:
            print(name, "not found")
            continue
        x, y, r = det
        P = backproject(Tb, x, y)
        Px = backproject(Tb, x + r, y)
        Py = backproject(Tb, x, y + r)
        diam = (np.linalg.norm(Px - P) + np.linalg.norm(Py - P))
        z_plane = PLANE[0] * P[0] + PLANE[1] * P[1] + PLANE[2]
        results[name] = {
            "px": [round(float(x), 1), round(float(y), 1), round(float(r), 1)],
            "base_xyz_m": P.round(4).tolist(),
            "diameter_mm": round(float(diam) * 1000, 1),
            "height_above_plane_mm": round(float(P[2] - z_plane) * 1000, 1),
        }
        cv2.circle(out, (int(x), int(y)), int(r), color, 2)
        cv2.circle(out, (int(x), int(y)), 3, color, -1)
        print(name, results[name])
    cv2.imwrite(r"E:\arm\outputs\brain\frames\task_located.jpg", out)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
