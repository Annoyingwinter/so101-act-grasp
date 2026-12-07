"""Identify the end-effector camera: capture one MSMF camera while the arm pans,
and report how much the view changes.

MSMF indices on this machine: 0 = wrist camera (0C45:636B), 1 = laptop HD Webcam.
Disabling OpenCV's MSMF hardware colour transform cuts the open from ~60 s to ~0.3 s.

Run with:  $env:PYTHONPATH="C:\\Users\\Public\\opencv_msmf"; python scripts\\id_wrist_cam.py --camera 0
"""

import argparse
import math
import os
import sys
import time

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig


def grab(cap, n=8):
    frames = []
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            frames.append(f.astype(np.float32))
    if not frames:
        return None
    return np.mean(frames, axis=0).astype(np.uint8)


def diff(a, b):
    ga = cv2.cvtColor(cv2.resize(a, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.int16)
    gb = cv2.cvtColor(cv2.resize(b, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.int16)
    return float(np.abs(ga - gb).mean() / 255.0 * 100.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--port", default="COM7")
    ap.add_argument("--id", default="so101_follower")
    ap.add_argument("--delta", type=float, default=15.0)
    ap.add_argument("--joint", default="shoulder_pan")
    ap.add_argument("--out", default=os.path.join("outputs", "wrist_id"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    if not cap.isOpened():
        print("camera not opened")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id, max_relative_target=4.0))
    robot.bus.connect()
    try:
        present = robot.bus.sync_read("Present_Position")
        robot.bus.sync_write("Goal_Position", present)
        robot.configure()
        start = robot.bus.sync_read("Present_Position")
        base = grab(cap)
        cv2.imwrite(os.path.join(args.out, f"cam{args.camera}_a_home.png"), base)

        target = dict(start)
        target[args.joint] = start[args.joint] + args.delta
        hz = 20.0
        ticks = int(2.5 * hz)
        for i in range(1, ticks + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * i / ticks)
            cmd = {k: start[k] + (target[k] - start[k]) * a for k in start}
            robot.bus.sync_write("Goal_Position", cmd)
            time.sleep(1 / hz)
        time.sleep(0.5)
        panned = robot.bus.sync_read("Present_Position")
        moved = grab(cap)
        cv2.imwrite(os.path.join(args.out, f"cam{args.camera}_b_panned.png"), moved)
        d1 = diff(base, moved)
        print(f"pan commanded {args.delta:+.1f} deg, measured {panned[args.joint] - start[args.joint]:+.1f} deg")
        print(f"view change home->panned: {d1:.1f}%")

        # back home
        src = dict(panned)
        for i in range(1, ticks + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * i / ticks)
            cmd = {k: src[k] + (start[k] - src[k]) * a for k in src}
            robot.bus.sync_write("Goal_Position", cmd)
            time.sleep(1 / hz)
        time.sleep(0.5)
        back = grab(cap)
        cv2.imwrite(os.path.join(args.out, f"cam{args.camera}_c_back.png"), back)
        print(f"view change panned->home: {diff(moved, back):.1f}%")
        print("verdict:", "END-EFFECTOR CAMERA" if d1 > 8 else "not on the arm (fixed view)")
        return 0
    finally:
        robot.bus.disconnect(disable_torque=False)
        cap.release()


if __name__ == "__main__":
    sys.exit(main())



