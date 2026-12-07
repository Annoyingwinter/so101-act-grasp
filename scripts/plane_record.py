"""记录关节角，供平面拟合使用。

轮询控制台 /api/state，把 5 个关节的实测角度写进 CSV。
用法：
    python plane_record.py --out E:\\arm\\outputs\\plane\\poses.csv --hz 5 --seconds 900
停止：创建同目录下的 STOP 文件，或到时间自动停。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.request

API = "http://127.0.0.1:8765/api/state"
KEYS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def fetch():
    with urllib.request.urlopen(API, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=900.0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    stop_file = os.path.join(os.path.dirname(args.out), "STOP")
    if os.path.exists(stop_file):
        os.remove(stop_file)

    f = open(args.out, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["t"] + KEYS + ["torque"])
    t0 = time.time()
    n = 0
    while time.time() - t0 < args.seconds:
        if os.path.exists(stop_file):
            print("stop file detected", flush=True)
            break
        try:
            s = fetch()
            w.writerow([round(time.time() - t0, 3)] + [round(float(s["present"][k]), 3) for k in KEYS] + [bool(s.get("torque"))])
            f.flush()
            n += 1
        except Exception as exc:
            print("poll failed:", exc, flush=True)
        time.sleep(max(0.0, 1.0 / args.hz))
    f.close()
    print(f"wrote {n} samples to {args.out}", flush=True)


if __name__ == "__main__":
    main()
