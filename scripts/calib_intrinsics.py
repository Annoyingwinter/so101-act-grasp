import json
import sys

import cv2
import numpy as np

sys.path.insert(0, r"E:\arm\scripts")

records = json.loads(open(r"E:\arm\outputs\calib\wrist_poses_20261117_195443.json", encoding="utf-8").read())
s = 0.060
objp = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float32)
objpoints = [objp.copy() for _ in records]
imgpoints = [np.array(r["corners"], np.float32).reshape(-1, 1, 2) for r in records]
flags = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, (640, 480), None, None, flags=flags)
print("rms", rms)
print("K\n", K)
print("dist", dist.ravel())
for i, (rv, tv) in enumerate(zip(rvecs, tvecs)):
    print(i, "t=", np.round(tv.ravel(), 3), "r=", np.round(rv.ravel(), 3))
