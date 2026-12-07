import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"E:\arm\scripts")
import wrist_calib as wc

raw = Path(r"E:\arm\outputs\calib\wrist_poses_20261117_195443.json")
records = json.loads(raw.read_text(encoding="utf-8"))
table = lambda x, y: -0.0523 * x + 0.0378 * y - 0.0140
best = None
for fx in range(200, 601, 25):
    out = wc.handeye(records, fx)
    if not out:
        continue
    res, proj = out
    for name, r in res.items():
        m = np.array(r["mean_xyz_m"])
        z_err = (m[2] - table(m[0], m[1])) * 1000
        score = abs(z_err) + r["spread_mm"] * 0.5
        if best is None or score < best[0]:
            best = (score, fx, name, r, proj, z_err)
        print("fx=%3d %-7s spread=%5.2fmm z_err=%7.1fmm pnp=%.2fpx" %
              (fx, name, r["spread_mm"], z_err, proj))
if best:
    score, fx, name, r, proj, z_err = best
    print("\nBEST fx=%d method=%s spread=%.2fmm z_err=%.1fmm pnp=%.2fpx" %
          (fx, name, r["spread_mm"], z_err, proj))
    print("T_tip_cam=\n", np.round(r["X"], 4))
    print("marker_base_mean=", r["mean_xyz_m"])
