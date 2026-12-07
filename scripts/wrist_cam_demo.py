"""Connect the SO-101 follower arm, run a small scripted joint-space demo and record
what the (end-effector) camera sees while the arm moves.

Why this script opens the camera itself
---------------------------------------
The camera is opened through plain OpenCV with an explicit backend, so the run is
independent of LeRobot's camera wrapper. The wrist camera (USB\VID_0C45&PID_636B)
is **MSMF-only** on this machine: DirectShow cannot even enumerate it, and the
conda `cv2` has no MSMF backend, so run with the isolated OpenCV build:

    $env:PYTHONPATH="C:\\Users\\Public\\opencv_msmf"

MSMF would normally take ~60 s per open because OpenCV asks Media Foundation for a
hardware colour transform that this camera never satisfies. Disabling it brings the
open down to ~0.3 s, and the script sets that variable itself before importing cv2.

Camera indices under MSMF: 0 = wrist camera, 1 = laptop HD Webcam. Always pass
`--camera 0` for the arm's view.

    python scripts\\wrist_cam_demo.py --camera 0 --verify-camera

Safety behaviour
----------------
* After the serial port opens, the present pose is written back as the goal *before*
  torque is enabled, so the arm holds where it is instead of snapping to a stale goal.
* Every waypoint is clamped inside the calibrated range with a margin.
* Motion is cosine-eased between waypoints and clipped per step by `--max-step`.
* On Ctrl+C or any exception the arm is left holding its current pose.

Outputs (per run, under <out>/wristcam_<timestamp>/)
-----------------------------------------------------
  wrist_view.mp4    camera video, paced at the capture rate
  keyframes/*.png   labelled snapshots at each waypoint
  contact_sheet.png 2x3 overview
  poses.csv         timestamped joint positions + scene-change score
  report.json       run metadata, safety limits, per-segment scene-change scores
  report.md         Chinese summary
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

BODY_MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_MOTORS = [*BODY_MOTORS, "gripper"]
RES = 4095  # STS3215 encoder counts per turn

BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "auto": cv2.CAP_ANY}


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def deg_limits(robot: SO101Follower, margin_deg: float = 6.0) -> dict[str, tuple[float, float]]:
    limits: dict[str, tuple[float, float]] = {}
    for motor in BODY_MOTORS:
        cal = robot.calibration[motor]
        mid = (cal.range_min + cal.range_max) / 2
        lo = (cal.range_min - mid) * 360.0 / RES
        hi = (cal.range_max - mid) * 360.0 / RES
        if hi < lo:
            lo, hi = hi, lo
        limits[motor] = (lo + margin_deg, hi - margin_deg)
    limits["gripper"] = (5.0, 95.0)  # 0-100 normalised
    return limits


def clamp_pose(pose: dict[str, float], limits: dict[str, tuple[float, float]]) -> dict[str, float]:
    out = {}
    for motor, value in pose.items():
        lo, hi = limits[motor]
        clipped = min(hi, max(lo, float(value)))
        if abs(clipped - value) > 1e-6:
            print(f"  [clamp] {motor}: {value:.1f} -> {clipped:.1f} (limit {lo:.1f}..{hi:.1f})")
        out[motor] = clipped
    return out


def ease(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, t)))


def scene_change(frame_bgr: np.ndarray, baseline_gray: np.ndarray) -> float:
    gray = cv2.cvtColor(cv2.resize(frame_bgr, (160, 120)), cv2.COLOR_BGR2GRAY)
    return float(np.abs(gray.astype(np.int16) - baseline_gray.astype(np.int16)).mean() / 255.0 * 100.0)


def build_segments(scale: float) -> list[dict]:
    """Waypoints relative to the start pose. The arm is lifted first so the end
    effector has clearance over the desk before any wrist motion happens."""
    amp = lambda d: round(d * scale, 2)  # noqa: E731
    return [
        {"name": "hold_start", "delta": {}, "duration": 1.4, "key": "01_start"},
        {"name": "lift_up", "delta": {"shoulder_lift": amp(10)}, "duration": 2.6, "key": "02_lift_up"},
        {"name": "lift_hold", "delta": {"shoulder_lift": amp(10)}, "duration": 0.6},
        {"name": "pan_left", "delta": {"shoulder_lift": amp(10), "shoulder_pan": amp(12)}, "duration": 2.4, "key": "03_pan_left"},
        {"name": "pan_left_hold", "delta": {"shoulder_lift": amp(10), "shoulder_pan": amp(12)}, "duration": 0.6},
        {"name": "pan_right", "delta": {"shoulder_lift": amp(10), "shoulder_pan": amp(-12)}, "duration": 4.0, "key": "04_pan_right"},
        {"name": "pan_right_hold", "delta": {"shoulder_lift": amp(10), "shoulder_pan": amp(-12)}, "duration": 0.6},
        {"name": "pan_home", "delta": {"shoulder_lift": amp(10)}, "duration": 2.4},
        {"name": "wrist_tilt", "delta": {"shoulder_lift": amp(10), "wrist_flex": amp(12)}, "duration": 2.0, "key": "05_wrist_tilt"},
        {"name": "wrist_tilt_hold", "delta": {"shoulder_lift": amp(10), "wrist_flex": amp(12)}, "duration": 0.6},
        {"name": "wrist_tilt_home", "delta": {"shoulder_lift": amp(10)}, "duration": 2.0},
        {"name": "roll_cw", "delta": {"shoulder_lift": amp(10), "wrist_roll": amp(35)}, "duration": 2.2, "key": "06_roll_cw"},
        {"name": "roll_cw_hold", "delta": {"shoulder_lift": amp(10), "wrist_roll": amp(35)}, "duration": 0.6},
        {"name": "roll_ccw", "delta": {"shoulder_lift": amp(10), "wrist_roll": amp(-35)}, "duration": 4.0},
        {"name": "roll_home", "delta": {"shoulder_lift": amp(10)}, "duration": 3.0},
        {"name": "gripper_close", "delta": {"shoulder_lift": amp(10), "gripper": 3.0}, "duration": 1.6},
        {"name": "gripper_open", "delta": {"shoulder_lift": amp(10), "gripper": 65.0 if scale > 0.6 else 40.0}, "duration": 1.6},
        {"name": "return_home", "delta": {}, "duration": 3.0, "key": "07_back_home"},
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM7")
    ap.add_argument("--id", default="so101_follower")
    ap.add_argument("--camera", type=int, default=1, help="OpenCV camera index for the end-effector camera")
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="msmf")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--control-hz", type=float, default=20.0)
    ap.add_argument("--capture-hz", type=float, default=10.0)
    ap.add_argument("--max-step", type=float, default=6.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--verify-camera", action="store_true", help="pan a few degrees first and check the view actually moves")
    ap.add_argument("--dry-run", action="store_true", help="connect + snapshot only, no motion")
    ap.add_argument("--release", action="store_true", help="disable torque on exit (arm goes limp)")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ensure_dir(os.path.join(args.out, f"wristcam_{run_id}"))
    key_dir = ensure_dir(os.path.join(out_dir, "keyframes"))

    cap = cv2.VideoCapture(args.camera, BACKENDS[args.backend])
    if not cap.isOpened():
        print(f"[demo] camera {args.camera} did not open with {args.backend}", file=sys.stderr)
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, max(10, int(args.capture_hz)))
    time.sleep(0.8)
    for _ in range(8):
        cap.read()
    print(f"[demo] camera {args.camera} via {args.backend}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    cfg = SO101FollowerConfig(
        port=args.port,
        id=args.id,
        max_relative_target=args.max_step,
        disable_torque_on_disconnect=bool(args.release),
    )
    robot = SO101Follower(cfg)
    if not robot.calibration:
        print(f"[demo] no calibration for '{args.id}' at {robot.calibration_fpath}", file=sys.stderr)
        return 2

    robot.bus.connect()
    try:
        present = robot.bus.sync_read("Present_Position")
        print("[demo] present pose:", {k: round(v, 1) for k, v in present.items()})
        robot.bus.sync_write("Goal_Position", present)  # torque is still off here
        robot.configure()                               # writes PID, re-enables torque
        for cam in robot.cameras.values():
            cam.connect()
    except Exception:
        robot.bus.disconnect(disable_torque=True)
        cap.release()
        raise

    limits = deg_limits(robot)
    print("[demo] limits (deg):", {k: (round(v[0], 1), round(v[1], 1)) for k, v in limits.items()})
    start_pose = clamp_pose(present, limits)
    robot.bus.sync_write("Goal_Position", start_pose)
    time.sleep(0.8)

    def grab(n: int = 6) -> np.ndarray:
        frame = None
        for _ in range(n):
            ok, f = cap.read()
            if ok:
                frame = f
        if frame is None:
            raise RuntimeError("camera returned no frame")
        return frame

    baseline = grab()
    base_gray = cv2.cvtColor(cv2.resize(baseline, (160, 120)), cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(key_dir, "01_start.png"), baseline)

    cur_pose = start_pose.copy()
    samples: list[dict] = []
    keyframes: dict[str, tuple[str, np.ndarray]] = {"01_start": ("01_start", baseline.copy())}
    segment_stats: list[dict] = []
    t0 = time.perf_counter()

    video_path = os.path.join(out_dir, "wrist_view.mp4")
    vw = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), args.capture_hz,
                         (baseline.shape[1], baseline.shape[0]))

    def record_frame(label: str, pose_deg: dict[str, float]) -> float:
        frame = grab(2)
        score = scene_change(frame, base_gray)
        vw.write(frame)
        samples.append(
            {
                "t": round(time.perf_counter() - t0, 3),
                **{m: round(float(pose_deg.get(m, 0.0)), 2) for m in ALL_MOTORS},
                "scene_change_pct": round(score, 2),
            }
        )
        return score

    def move_to(target: dict[str, float], duration: float, label: str) -> float:
        nonlocal cur_pose
        src = cur_pose.copy()
        ticks = max(1, int(duration * args.control_hz))
        cap_every = max(1, int(round(args.control_hz / args.capture_hz)))
        score = 0.0
        for i in range(1, ticks + 1):
            a = ease(i / ticks)
            cmd = {m: src[m] + (target[m] - src[m]) * a for m in ALL_MOTORS}
            robot.bus.sync_write("Goal_Position", cmd)
            cur_pose = cmd
            if i % cap_every == 0 or i == ticks:
                score = record_frame(label, cmd)
            time.sleep(1.0 / args.control_hz)
        return score

    verification = None
    try:
        if args.verify_camera:
            print("[demo] verifying the camera is mounted on the end effector ...")
            pre = grab()
            target = dict(start_pose)
            target["shoulder_pan"] = start_pose["shoulder_pan"] + 10
            target = clamp_pose(target, limits)
            move_to(target, 1.8, "verify_pan")
            post = grab()
            delta = scene_change(post, cv2.cvtColor(cv2.resize(pre, (160, 120)), cv2.COLOR_BGR2GRAY))
            move_to(start_pose, 1.8, "verify_back")
            verification = round(delta, 2)
            print(f"[demo] verify: +10 deg pan changed the view by {delta:.1f}% "
                  f"({'OK, camera moves with the arm' if delta > 2 else 'camera does NOT follow the arm'})")

        if args.dry_run:
            for _ in range(4):
                record_frame("dry", cur_pose)
                time.sleep(0.2)
        else:
            for seg in build_segments(args.scale):
                target = clamp_pose({m: start_pose[m] + seg["delta"].get(m, 0.0) for m in ALL_MOTORS}, limits)
                print(f"[demo] {seg['name']:<18} {seg['duration']:.1f}s")
                score = move_to(target, seg["duration"], seg["name"])
                segment_stats.append(
                    {"segment": seg["name"], "duration": seg["duration"], "scene_change_pct": round(score, 2)}
                )
                if seg.get("key"):
                    frame = grab()
                    cv2.putText(frame, seg["name"], (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.imwrite(os.path.join(key_dir, f"{seg['key']}.png"), frame)
                    keyframes[seg["key"]] = (seg["name"], frame)
    except KeyboardInterrupt:
        print("\n[demo] interrupted; holding current pose")
    finally:
        vw.release()

    if not args.dry_run:
        try:
            move_to(start_pose, 2.5, "settle_home")
        except Exception as exc:
            print(f"[demo] return-home failed: {exc}", file=sys.stderr)

    final_pose = robot.bus.sync_read("Present_Position")
    print("[demo] final pose:", {k: round(v, 1) for k, v in final_pose.items()})

    if keyframes:
        tiles = []
        for name, img in keyframes.values():
            tile = cv2.resize(img, (400, 300))
            cv2.putText(tile, name, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            tiles.append(tile)
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
        cv2.imwrite(os.path.join(out_dir, "contact_sheet.png"), np.vstack(rows))

    csv_path = os.path.join(out_dir, "poses.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("t," + ",".join(ALL_MOTORS) + ",scene_change_pct\n")
        for row in samples:
            f.write(f"{row['t']}," + ",".join(str(row[m]) for m in ALL_MOTORS) + f",{row['scene_change_pct']}\n")

    max_score = max((s["scene_change_pct"] for s in samples), default=0.0)
    report = {
        "run_id": run_id,
        "port": args.port,
        "robot_id": args.id,
        "calibration_file": str(robot.calibration_fpath),
        "camera": {"index": args.camera, "backend": args.backend,
                   "resolution": [baseline.shape[1], baseline.shape[0]]},
        "camera_moves_with_arm_pct": verification,
        "dry_run": bool(args.dry_run),
        "scale": args.scale,
        "control_hz": args.control_hz,
        "capture_hz": args.capture_hz,
        "max_step_deg": args.max_step,
        "limits_deg": {k: [round(v[0], 2), round(v[1], 2)] for k, v in limits.items()},
        "start_pose": {k: round(float(v), 2) for k, v in start_pose.items()},
        "final_pose": {k: round(float(v), 2) for k, v in final_pose.items()},
        "frames": len(samples),
        "max_scene_change_pct": round(max_score, 2),
        "segments": segment_stats,
        "outputs": {"video": video_path, "contact_sheet": os.path.join(out_dir, "contact_sheet.png"),
                    "poses_csv": csv_path, "keyframes": key_dir},
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md = [
        f"# 从臂运动 + 相机观测 · {run_id}",
        "",
        "## 连接",
        f"- 串口 `{args.port}`，标定 id `{args.id}`，标定文件 `{robot.calibration_fpath}`",
        f"- 相机：index `{args.camera}`（{args.backend}），{baseline.shape[1]}×{baseline.shape[0]}",
        f"- 控制 {args.control_hz} Hz，单步限幅 {args.max_step}°，动作幅度 ×{args.scale}",
        "",
        "## 姿态（度 / 夹爪 0–100）",
        "",
        "| 关节 | 起始 | 结束 |",
        "| --- | --- | --- |",
    ]
    for m in ALL_MOTORS:
        md.append(f"| {m} | {start_pose[m]:.1f} | {final_pose[m]:.1f} |")
    if verification is not None:
        md += ["", f"相机随臂运动自检：**{verification:.1f}%** 画面变化 "
                  + ("（相机确实装在末端）" if verification > 2 else "（相机未随末端运动）")]
    md += ["", "## 动作段与画面变化", "", "| 段 | 时长(s) | 画面变化(%) |", "| --- | --- | --- |"]
    for s in segment_stats:
        md.append(f"| {s['segment']} | {s['duration']:.1f} | {s['scene_change_pct']:.1f} |")
    md += ["", f"- 最大画面变化 {max_score:.1f}%，采集 {len(samples)} 帧",
           "", "## 产物", f"- `wrist_view.mp4`、`keyframes/`、`contact_sheet.png`、`poses.csv`、`report.json`"]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    for c in robot.cameras.values():
        try:
            c.disconnect()
        except Exception:
            pass
    robot.bus.disconnect(disable_torque=bool(args.release))
    cap.release()
    print(f"[demo] done. torque {'released' if args.release else 'holding'}; outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


