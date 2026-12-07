"""SO-101 从臂实时控制台（本地网页）

不需要“烧录/编译”：LeRobot 的六个 STS3215 舵机是串口位置控制，后台线程以 30 Hz
把目标角度写入 Goal_Position，前端滑块改的就是这个目标值，因此参数一改立刻运动。

启动：
    $env:PYTHONPATH="C:\\Users\\Public\\opencv_msmf"      # 只有 MSMF 版 OpenCV 能开末端相机
    python scripts\\arm_console.py --port COM7 --camera 0 --http-port 8765

末端相机只能走 MSMF，且必须关掉 OpenCV 的 MSMF 硬件色彩转换，否则每次打开要等约 60 s；
脚本已自动设置 OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0，打开时间约 0.3 s。

然后浏览器打开 http://127.0.0.1:8765

安全设计
--------
* 连接后先把“当前角度”写回成目标，再使能扭矩，避免上电跳变。
* 所有目标都按标定范围（留 7° 余量）夹紧；每个控制拍再按 --speed 做速度限幅。
* “冻结”把目标设为当前实测角度；“释放扭矩”断力矩（手臂会自然下垂），需手动扶住。
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import threading
import time

# 末端相机（0C45:636B）只有 MSMF 能开；OpenCV 默认走硬件色彩转换时每次打开会等
# ~60 s 超时。关掉 HW transforms 后同一台相机 0.28 s 就能出图，这一行必须在 import cv2 之前。
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_vision import ArucoFinder, YoloV8, classes_in
from skill_runner import SkillRunner
from demo_recorder import DemoRecorder

BODY = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL = [*BODY, "gripper"]
RES = 4095
MARGIN = 7.0

BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "auto": cv2.CAP_ANY}
UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_console_ui.html")

# 俯视画面默认裁剪框（归一化 x0, y0, x1, y1）：只留桌面工作区，切掉笔记本/人/电源/地面
DEFAULT_OVERHEAD_ROI = (0.20, 0.28, 0.73, 0.89)


def parse_roi(value) -> tuple[float, float, float, float]:
    """接受 "x0,y0,x1,y1" 字符串或四元组；>1 的数按百分比处理；空/"full" = 全幅。"""
    if isinstance(value, str):
        if value.strip().lower() in ("", "full", "全幅", "none"):
            return (0.0, 0.0, 1.0, 1.0)
        parts = value.replace("；", ";").replace("，", ",").replace(";", ",").split(",")
    else:
        parts = list(value)
        if parts and all(p is None for p in parts):
            raise ValueError("裁剪框要给 4 个数：x0,y0,x1,y1（0–1 或百分比）")
    parts = [p for p in parts if str(p).strip() != ""]
    if len(parts) != 4:
        raise ValueError("裁剪框要给 4 个数：x0,y0,x1,y1（0–1 或百分比）")
    nums = [float(p) for p in parts]
    if max(nums) > 1.0:
        nums = [n / 100.0 for n in nums]
    x0, y0, x1, y1 = [min(1.0, max(0.0, n)) for n in nums]
    if x1 - x0 < 0.05 or y1 - y0 < 0.05:
        raise ValueError("裁剪框太小或方向不对：要满足 x1>x0、y1>y0，且宽高至少各 5%")
    return (x0, y0, x1, y1)


class ArmSession:
    def __init__(self, port: str, robot_id: str, camera_index: int, backend: str,
                 control_hz: float = 30.0, speed: float = 35.0,
                 overhead_index: int | None = 1, overhead_view_width: int = 1280,
                 overhead_width: int = 1920, overhead_height: int = 1080,
                 overhead_roi=None, read_hz: float = 30.0):
        self.lock = threading.RLock()
        self.control_hz = control_hz
        # Present_Position 读回频率：原来硬编码 5 Hz，LLM/伺服拿到的角度最多滞后 200 ms
        self.read_hz = max(1.0, min(float(read_hz), float(control_hz)))
        self._present_t = 0.0          # 最近一次读回的 time.time()
        self._loop_ms = 0.0            # 控制环单拍耗时（EMA），用来确认读回没拖慢写入
        # /api/observation 的编码缓存：(相机, max_side, quality) -> (帧时间戳, base64, w, h)
        self._obs_cache: dict[tuple, tuple] = {}
        self._obs_lock = threading.Lock()
        self._stop = threading.Event()

        t0 = time.perf_counter()
        self.robot = SO101Follower(SO101FollowerConfig(
            port=port, id=robot_id, max_relative_target=None, disable_torque_on_disconnect=False
        ))
        if not self.robot.calibration:
            raise RuntimeError(f"找不到标定文件 {self.robot.calibration_fpath}")

        self.robot.bus.connect()
        present = self.robot.bus.sync_read("Present_Position")
        self.robot.bus.sync_write("Goal_Position", present)   # 力矩未开时先对齐目标
        self.robot.configure()                                # 写 PID 并使能力矩
        self.robot.bus.sync_write("Goal_Position", present)
        self._present = dict(present)
        self._target = dict(present)
        self._cur = dict(present)
        # 回中姿态存盘：否则每次重启都要用“启动那一刻”的位形，手臂下垂后会越回越低
        self._home_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "home_pose.json")
        self._home = dict(present)
        try:
            if os.path.exists(self._home_path):
                with open(self._home_path) as fh:
                    saved = json.load(fh)
                self._home = {m: float(saved[m]) for m in ALL if m in saved} | \
                             {m: self._home[m] for m in ALL if m not in saved}
            else:
                with open(self._home_path, "w") as fh:
                    json.dump({m: round(float(v), 2) for m, v in self._home.items()}, fh, indent=2)
        except Exception as exc:
            print("[console] home pose load failed:", exc, file=sys.stderr)
        self._speed = speed
        self._torque = True
        self._seq_name = ""
        self._seq_running = False
        self._seq_cancel = threading.Event()
        print(f"[console] 串口 {port} 就绪，用时 {time.perf_counter() - t0:.2f}s", flush=True)

        self.limits = self._compute_limits()

        # 相机：放到后台线程里打开，避免拖慢界面启动
        self.camera_index = camera_index
        self.backend = backend
        self._cap = None
        self._camera_ok = False
        self._camera_fps = 0.0
        self._camera_mean = 0.0
        self._vision = {"motion": 0.0, "cx": 0.5, "cy": 0.5, "bright": 0.0, "ts": 0.0}
        self._moving_at = 0.0
        # 视觉伺服：把用户点选的那一点挪到画面中心（本地 30 Hz 闭环）
        self._servo = {
            "active": False, "phase": "idle", "u": 0.5, "v": 0.5,
            "tpl": None, "pos": None, "p0": None, "gain_pan": 0.0, "gain_tilt": 0.0,
            "err": [1.0, 1.0], "score": 0.0, "lost": 0, "t": 0.0, "iters": 0,
            "message": "", "converged_at": None,
        }
        self._jpeg = None
        self._jpeg_t = 0.0             # 腕部最新帧的采集时间 time.time()
        self._wrist_pack = None        # (BGR 帧, 时间戳, JPEG)，相机线程整体替换，读方不加锁也一致
        self._oh_pack = None           # 俯视同上（帧是裁剪缩放后的 view）
        # 检测器：ArUco 每 3 帧跑一次（毫秒级）；YOLO 只在 /api/detect 时按需跑（~73 ms）
        self._latest_frame = None
        self._markers: list[dict] = []
        self._detections: list[dict] = []
        self._aruco = ArucoFinder()
        self._yolo = None
        self._yolo_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "models", "yolov8n.onnx")
        self._cam_frame_no = 0
        self._camera_thread = threading.Thread(target=self._camera_loop, daemon=True)

        # 俯视相机（默认 MSMF #1 = 2MP USB Camera）：只做显示，不进视觉伺服链路
        self.overhead_index = overhead_index
        self._oh_cap = None
        self._oh_ok = False
        self._oh_fps = 0.0
        self._oh_mean = 0.0
        self._oh_jpeg = None
        self._oh_jpeg_t = 0.0          # 俯视最新帧的采集时间 time.time()
        self._oh_view = None           # 裁剪 + 缩放后的俯视图（/api/observation 从这里再缩）
        self._oh_frame = None
        self._oh_size = (0, 0)
        self._oh_view_width = int(overhead_view_width)
        self._oh_width = int(overhead_width)
        self._oh_height = int(overhead_height)
        self._oh_roi_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                         "overhead_roi.json")
        self._oh_roi = self._load_overhead_roi(overhead_roi)
        self._oh_thread = None
        if overhead_index is not None and overhead_index >= 0:
            self._oh_thread = threading.Thread(target=self._overhead_loop, daemon=True)

        # 学习到的策略作为技能（skills.json），在本进程里跑，共用限位与限速
        self.skills = SkillRunner(self)
        # 示教录制：主臂遥操作 + 与技能推理同一条取图管线写 LeRobot 数据集
        self.recorder = DemoRecorder(self)

    # ---------------------------------------------------------------- helpers
    def _compute_limits(self):
        limits = {}
        for motor in BODY:
            cal = self.robot.calibration[motor]
            mid = (cal.range_min + cal.range_max) / 2
            lo = (cal.range_min - mid) * 360.0 / RES
            hi = (cal.range_max - mid) * 360.0 / RES
            if hi < lo:
                lo, hi = hi, lo
            limits[motor] = [round(lo + MARGIN, 1), round(hi - MARGIN, 1)]
        limits["gripper"] = [5.0, 95.0]
        return limits

    def _clamp(self, joints: dict[str, float]) -> dict[str, float]:
        out = {}
        for m, v in joints.items():
            if m not in self.limits:
                continue
            lo, hi = self.limits[m]
            out[m] = min(hi, max(lo, float(v)))
        return out

    # ------------------------------------------------------- 俯视裁剪框
    def _load_overhead_roi(self, value):
        """优先级：命令行 --overhead-roi > 项目根 overhead_roi.json > 默认框。"""
        if value is not None:
            try:
                return parse_roi(value)
            except Exception as exc:
                print("[console] --overhead-roi 无效，改用默认:", exc, file=sys.stderr)
        try:
            if os.path.exists(self._oh_roi_path):
                with open(self._oh_roi_path) as fh:
                    d = json.load(fh)
                return parse_roi([d["x0"], d["y0"], d["x1"], d["y1"]])
        except Exception as exc:
            print("[console] overhead_roi.json 读取失败，改用默认:", exc, file=sys.stderr)
        return DEFAULT_OVERHEAD_ROI

    def set_overhead_roi(self, roi):
        r = parse_roi(roi)
        with self.lock:
            self._oh_roi = r
        try:
            with open(self._oh_roi_path, "w") as fh:
                json.dump({"x0": r[0], "y0": r[1], "x1": r[2], "y1": r[3]}, fh, indent=2)
        except Exception as exc:
            print("[console] overhead_roi.json 写入失败:", exc, file=sys.stderr)
        return r

    # ---------------------------------------------------------------- threads
    def start(self):
        threading.Thread(target=self._control_loop, daemon=True).start()
        self._camera_thread.start()
        if self._oh_thread is not None:
            self._oh_thread.start()

    def _control_loop(self):
        dt = 1.0 / self.control_hz
        read_dt = 1.0 / self.read_hz
        last_read = 0.0
        while not self._stop.is_set():
            t0 = time.perf_counter()
            with self.lock:
                goal = dict(self._target)
                speed = self._speed
                torque = self._torque
            if torque:
                step = max(1.0, speed) * dt
                for m in ALL:
                    d = goal[m] - self._cur[m]
                    self._cur[m] += max(-step, min(step, d))
                try:
                    self.robot.bus.sync_write("Goal_Position", self._cur)
                except Exception as exc:
                    print("[console] write failed:", exc, file=sys.stderr)
            if time.perf_counter() - last_read >= read_dt * 0.95:
                try:
                    present = self.robot.bus.sync_read("Present_Position")
                    with self.lock:
                        self._present = dict(present)
                        self._present_t = time.time()
                        if not torque:
                            self._cur = dict(present)
                except Exception as exc:
                    print("[console] read failed:", exc, file=sys.stderr)
                last_read = time.perf_counter()
            used = time.perf_counter() - t0
            self._loop_ms = used * 1000 if self._loop_ms <= 0 else 0.9 * self._loop_ms + 0.1 * used * 1000
            time.sleep(max(0.0, dt - used))

    def _reopen_wrist_cap(self):
        self._camera_ok = False
        try:
            self._cap.release()
        except Exception:
            pass
        time.sleep(0.8)
        self._cap = cv2.VideoCapture(self.camera_index, BACKENDS[self.backend])
        self._camera_ok = self._cap.isOpened()
        if self._camera_ok:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._cap.set(cv2.CAP_PROP_FPS, 30)
        print(f"[console] 腕部相机重开 ok={self._camera_ok}", flush=True)

    def _reopen_overhead_cap(self):
        self._oh_ok = False
        try:
            self._oh_cap.release()
        except Exception:
            pass
        time.sleep(0.8)
        self._oh_cap = cv2.VideoCapture(self.overhead_index, BACKENDS[self.backend])
        self._oh_ok = self._oh_cap.isOpened()
        if self._oh_ok:
            self._oh_cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._oh_width)
            self._oh_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._oh_height)
            self._oh_cap.set(cv2.CAP_PROP_FPS, 30)
        print(f"[console] 俯视相机重开 ok={self._oh_ok}", flush=True)

    def _camera_loop(self):
        t_open = time.perf_counter()
        self._cap = cv2.VideoCapture(self.camera_index, BACKENDS[self.backend])
        self._camera_ok = self._cap.isOpened()
        print(f"[console] 相机 #{self.camera_index} {self.backend} 打开 "
              f"{time.perf_counter() - t_open:.2f}s ok={self._camera_ok}", flush=True)
        if not self._camera_ok:
            return
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        t_last = time.perf_counter()
        prev_gray = None
        moving_at = 0.0
        fail = 0
        prev_sig = None
        dup = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                fail += 1
                time.sleep(0.05)
                if fail >= 20:
                    self._reopen_wrist_cap()
                    fail = 0
                continue
            fail = 0
            sig = hash(frame[::8, ::8].tobytes())
            if sig == prev_sig:
                dup += 1
            else:
                dup, prev_sig = 0, sig
            if dup >= 90:
                print("[console] 腕部相机连续重复帧，重开", flush=True)
                self._reopen_wrist_cap()
                dup = 0
                continue
            t_cap = time.time()
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                self._jpeg = jpg.tobytes()
                self._jpeg_t = t_cap
                self._wrist_pack = (frame, t_cap, self._jpeg)   # 原子发布：同一帧的图/时间/JPEG
            # ---- 30 Hz 本地视觉：帧差运动能量 + 运动重心，耗时 ~0.3 ms
            small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
            gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            motion, cx, cy = 0.0, 0.5, 0.5
            if prev_gray is not None:
                d = cv2.absdiff(gray, prev_gray)
                motion = float(d.mean())
                if motion > 2.0:
                    ys, xs = np.where(d > 25)
                    if len(xs):
                        cx, cy = float(xs.mean()) / 160.0, float(ys.mean()) / 120.0
                        moving_at = time.time()
            prev_gray = gray
            self._latest_frame = frame
            self._cam_frame_no += 1
            if self._cam_frame_no % 3 == 0:
                try:
                    self._markers = self._aruco.detect(frame)
                except Exception as exc:
                    self._markers = []
                    print("[console] aruco failed:", exc, file=sys.stderr)
            if self._servo["active"]:
                try:
                    self._servo_step(gray)
                except Exception as exc:      # 闭环里出异常不能把相机线程带死
                    self.stop_servo(f"内部错误：{exc}")
            now = time.perf_counter()
            inst = 1.0 / max(1e-3, now - t_last)
            self._camera_fps = inst if self._camera_fps <= 0 else 0.85 * self._camera_fps + 0.15 * inst
            self._camera_mean = float(gray.mean())
            self._vision = {"motion": round(motion, 2), "cx": round(cx, 3), "cy": round(cy, 3),
                            "bright": round(self._camera_mean, 1), "ts": round(time.time(), 3)}
            self._moving_at = moving_at
            t_last = now
            time.sleep(0.02)

    def _overhead_loop(self):
        """俯视相机：1080p 采集，缩到 1280 宽出图推给页面（不进视觉伺服链路）。

        切分辨率后自动曝光要约 2~3 s 才收敛，前几帧会白成一团，所以先空转再发布。
        """
        idx = self.overhead_index
        t_open = time.perf_counter()
        self._oh_cap = cv2.VideoCapture(idx, BACKENDS[self.backend])
        self._oh_ok = self._oh_cap.isOpened()
        print(f"[console] 俯视相机 #{idx} {self.backend} 打开 "
              f"{time.perf_counter() - t_open:.2f}s ok={self._oh_ok}", flush=True)
        if not self._oh_ok:
            return
        self._oh_cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._oh_width)
        self._oh_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._oh_height)
        self._oh_cap.set(cv2.CAP_PROP_FPS, 30)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 2.0 and not self._stop.is_set():
            self._oh_cap.read()
        t_last = time.perf_counter()
        fail = 0
        prev_sig = None
        dup = 0
        while not self._stop.is_set():
            ok, frame = self._oh_cap.read()
            if not ok:
                fail += 1
                time.sleep(0.05)
                if fail >= 20:
                    self._reopen_overhead_cap()
                    fail = 0
                continue
            fail = 0
            sig = hash(frame[::8, ::8].tobytes())
            if sig == prev_sig:
                dup += 1
            else:
                dup, prev_sig = 0, sig
            if dup >= 90:
                print("[console] 俯视相机连续重复帧，重开", flush=True)
                self._reopen_overhead_cap()
                dup = 0
                continue
            with self.lock:
                roi = self._oh_roi
            h, w = frame.shape[:2]
            x0, y0, x1, y1 = roi
            crop = frame[int(round(y0 * h)):int(round(y1 * h)),
                         int(round(x0 * w)):int(round(x1 * w))]
            if crop.size == 0:          # 裁剪框异常时退回全幅，别让画面黑掉
                crop = frame
            if crop.shape[1] > self._oh_view_width:
                vh = max(1, int(round(crop.shape[0] * self._oh_view_width / crop.shape[1])))
                view = cv2.resize(crop, (self._oh_view_width, vh), interpolation=cv2.INTER_AREA)
            else:
                view = crop
            ok2, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok2:
                self._oh_view = view
                self._oh_jpeg = jpg.tobytes()
                self._oh_jpeg_t = time.time()
                self._oh_pack = (view, self._oh_jpeg_t, self._oh_jpeg)
            self._oh_frame = frame
            self._oh_size = (view.shape[1], view.shape[0])
            self._oh_mean = float(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY).mean())
            now = time.perf_counter()
            inst = 1.0 / max(1e-3, now - t_last)
            self._oh_fps = inst if self._oh_fps <= 0 else 0.85 * self._oh_fps + 0.15 * inst
            t_last = now
            time.sleep(0.02)

    def vision_snapshot(self):
        v = dict(self._vision)
        v["moving"] = (time.time() - self._moving_at) < 0.6
        return v

    # ------------------------------------------------------------- 视觉伺服
    def _clamp_joint(self, name: str, value: float) -> float:
        lo, hi = self.limits[name]
        return min(max(float(value), lo), hi)

    def start_servo(self, u: float, v: float):
        with self.lock:
            st = self._servo
            st.update({"active": True, "phase": "init", "u": float(u), "v": float(v),
                       "tpl": None, "pos": None, "p0": None,
                       "err": [1.0, 1.0], "score": 0.0, "lost": 0, "iters": 0,
                       "t": time.perf_counter(), "converged_at": None,
                       "message": "取模板"})
        self._seq_cancel.set()

    def stop_servo(self, message: str = "已停止"):
        with self.lock:
            st = self._servo
            st["active"] = False
            st["phase"] = "idle"
            st["message"] = message

    # --------------------------------------------------------------- 检测器
    def detect_objects(self, conf: float = 0.25, cls_filter: list[str] | None = None):
        if self._yolo is None:
            if not os.path.exists(self._yolo_path):
                raise RuntimeError("缺少模型文件 models/yolov8n.onnx")
            self._yolo = YoloV8(self._yolo_path, conf=conf)
        frame = self._latest_frame
        if frame is None:
            raise RuntimeError("相机还没有出画面")
        dets = self._yolo.detect(frame, conf=conf)
        if cls_filter:
            dets = [d for d in dets if d["cls"] in cls_filter]
        self._detections = dets
        return dets

    def aim_at(self, source: str, ident=None, cls=None):
        """把 ArUco 标记 / 检测到的物体 / 指定点 挪到画面中心。"""
        if source == "marker":
            if not self._markers:
                raise RuntimeError("画面里没有 ArUco 标记（把 marker png 显示在桌上）")
            if ident is None:
                m = self._markers[0]
            else:
                m = next((x for x in self._markers if x["id"] == int(ident)), None)
                if m is None:
                    raise RuntimeError(f"没有 id={ident} 的标记")
            self.start_servo(m["u"], m["v"])
            return {"source": "marker", **m}
        if source == "class":
            dets = self.detect_objects(cls_filter=[cls] if cls else None)
            if not dets:
                raise RuntimeError(f"没有检测到 {cls or '任何物体'}")
            d = dets[0]
            self.start_servo(d["u"], d["v"])
            return {"source": "detect", **d}
        raise RuntimeError(f"未知来源 {source}")

    def _track_patch(self, gray):
        st = self._servo
        h, w = gray.shape[:2]
        if st["tpl"] is None:
            half = 12
            x, y = int(st["u"] * w), int(st["v"] * h)
            x0, y0 = max(0, x - half), max(0, y - half)
            if x0 + 2 * half >= w or y0 + 2 * half >= h:
                return None
            st["tpl"] = gray[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
            st["pos"] = (x0 + half, y0 + half)
            return x0 + half, y0 + half, 1.0
        tpl = st["tpl"]
        th, tw = tpl.shape
        cx, cy = st["pos"]
        r = 26
        sx0, sy0 = max(0, cx - r - tw // 2), max(0, cy - r - th // 2)
        sx1, sy1 = min(w, cx + r + tw // 2 + 1), min(h, cy + r + th // 2 + 1)
        win = gray[sy0:sy1, sx0:sx1]
        if win.shape[0] < th or win.shape[1] < tw:
            return None
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        return sx0 + loc[0] + tw // 2, sy0 + loc[1] + th // 2, float(score)

    def _servo_step(self, gray):
        st = self._servo
        now = time.perf_counter()
        h, w = gray.shape[:2]
        tr = self._track_patch(gray)
        if tr is None:
            st["lost"] += 1
        else:
            nx, ny, score = tr
            st["pos"], st["score"] = (nx, ny), score
            st["lost"] = 0 if score > 0.45 else st["lost"] + 1
        if st["lost"] > 12:
            self.stop_servo("目标跟丢（画面里没有足够纹理）")
            return

        phase = st["phase"]
        if phase == "init":
            if st["pos"] is None:
                return
            st["p0"], st["phase"], st["t"] = st["pos"], "probe_pan", now
            st["message"] = "标定 pan 增益（+3°）"
            with self.lock:
                self._target["shoulder_pan"] = self._clamp_joint(
                    "shoulder_pan", self._target["shoulder_pan"] + 3.0)
            return

        if phase == "probe_pan":
            if now - st["t"] < 0.5:
                return
            s = ((st["pos"][0] - st["p0"][0]) / w) / 3.0
            g = -1.0 / s if abs(s) > 1e-4 else -30.0
            st["gain_pan"] = max(-30.0, min(30.0, g)) if abs(g) > 8 else -25.0
            st["p0"], st["phase"], st["t"] = st["pos"], "probe_tilt", now
            st["message"] = "标定 wrist_flex 增益（+3°）"
            with self.lock:
                self._target["wrist_flex"] = self._clamp_joint(
                    "wrist_flex", self._target["wrist_flex"] + 3.0)
            return

        if phase == "probe_tilt":
            if now - st["t"] < 0.5:
                return
            s = ((st["pos"][1] - st["p0"][1]) / h) / 3.0
            g = -1.0 / s if abs(s) > 1e-4 else -30.0
            st["gain_tilt"] = max(-30.0, min(30.0, g)) if abs(g) > 8 else -25.0
            st["phase"], st["t"], st["iters"] = "run", now, 0
            st["message"] = "对准中"
            return

        if phase == "run":
            if now - st["t"] > 12.0:
                self.stop_servo("超时（12 s 未收敛）")
                return
            du = (st["pos"][0] - w / 2.0) / w
            dv = (st["pos"][1] - h / 2.0) / h
            st["err"] = [round(du, 4), round(dv, 4)]
            st["iters"] += 1
            if abs(du) < 0.03 and abs(dv) < 0.03:
                st["converged_at"] = st["converged_at"] or now
                if now - st["converged_at"] > 0.4:
                    self.stop_servo(f"已对准（误差 {abs(du)*100:.1f}% / {abs(dv)*100:.1f}%）")
                return
            st["converged_at"] = None
            dp = max(-0.5, min(0.5, st["gain_pan"] * du))
            dt = max(-0.5, min(0.5, st["gain_tilt"] * dv))
            with self.lock:
                self._target["shoulder_pan"] = self._clamp_joint(
                    "shoulder_pan", self._target["shoulder_pan"] + dp)
                self._target["wrist_flex"] = self._clamp_joint(
                    "wrist_flex", self._target["wrist_flex"] + dt)

    # ---------------------------------------------------------------- commands
    def set_target(self, joints: dict[str, float], relative: bool = False):
        with self.lock:
            base = self._target if relative else {m: self._target[m] for m in ALL}
            merged = {m: base[m] + joints.get(m, 0.0) if relative else joints.get(m, base[m]) for m in ALL}
            self._target = self._clamp(merged)

    def freeze(self):
        with self.lock:
            self._target = dict(self._present)

    def go_home(self):
        with self.lock:
            self._target = dict(self._home)

    def set_speed(self, speed: float):
        with self.lock:
            self._speed = max(5.0, min(90.0, float(speed)))

    def set_torque(self, on: bool):
        with self.lock:
            if on and not self._torque:
                self.robot.bus.sync_write("Goal_Position", self._present)
                self._cur = dict(self._present)
                self._target = dict(self._present)
                self.robot.bus.enable_torque(num_retry=3)
                self._torque = True
            elif not on and self._torque:
                self.robot.bus.disable_torque(num_retry=3)
                self._torque = False

    def preset(self, name: str, amp: float):
        """把预设动作展开成 (时长, 目标角度) 列表，全部相对 home 位形。"""
        home = self._home
        amp = abs(float(amp))

        def pose(**kw):
            p = dict(home)
            p.update(kw)
            return self._clamp(p)

        if name == "pan":
            steps = [(2.2, pose(shoulder_pan=home["shoulder_pan"] + amp)),
                     (0.8, pose(shoulder_pan=home["shoulder_pan"] + amp)),
                     (4.4, pose(shoulder_pan=home["shoulder_pan"] - amp)),
                     (2.2, pose())]
        elif name == "nod":
            steps = [(1.8, pose(wrist_flex=home["wrist_flex"] + amp)),
                     (0.8, pose(wrist_flex=home["wrist_flex"] + amp)),
                     (3.6, pose(wrist_flex=home["wrist_flex"] - amp)),
                     (1.8, pose(wrist_flex=home["wrist_flex"] - amp)),
                     (1.8, pose())]
        elif name == "roll":
            steps = [(1.8, pose(wrist_roll=home["wrist_roll"] + amp)),
                     (0.8, pose(wrist_roll=home["wrist_roll"] + amp)),
                     (3.6, pose(wrist_roll=home["wrist_roll"] - amp)),
                     (1.8, pose(wrist_roll=home["wrist_roll"] - amp)),
                     (1.8, pose())]
        elif name == "lift":
            steps = [(2.4, pose(shoulder_lift=home["shoulder_lift"] + amp)),
                     (1.0, pose(shoulder_lift=home["shoulder_lift"] + amp)),
                     (2.4, pose())]
        elif name == "gripper":
            steps = [(1.6, pose(gripper=5.0)), (1.0, pose(gripper=5.0)),
                     (1.6, pose(gripper=min(95.0, max(60.0, amp * 3)))), (1.6, pose())]
        else:
            raise ValueError(f"unknown preset {name}")

        def runner():
            self._seq_running = True
            self._seq_name = name
            self._seq_cancel.clear()
            try:
                for dur, target in steps:
                    if self._seq_cancel.is_set():
                        break
                    with self.lock:
                        self._target = target
                    t_end = time.perf_counter() + dur
                    while time.perf_counter() < t_end:
                        if self._seq_cancel.is_set():
                            break
                        time.sleep(0.02)
            finally:
                self._seq_running = False
                self._seq_name = ""

        if self._seq_running:
            raise RuntimeError("已有动作在运行")
        threading.Thread(target=runner, daemon=True).start()

    def stop_sequence(self):
        self._seq_cancel.set()

    def state(self):
        with self.lock:
            return {
                "present": {m: round(float(v), 2) for m, v in self._present.items()},
                "target": {m: round(float(v), 2) for m, v in self._target.items()},
                "home": {m: round(float(v), 2) for m, v in self._home.items()},
                "limits": self.limits,
                "speed": round(self._speed, 1),
                "torque": self._torque,
                "present_age_ms": round((time.time() - self._present_t) * 1000, 1) if self._present_t else None,
                "read_hz": self.read_hz,
                "loop_ms": round(self._loop_ms, 2),
                "camera": {"index": self.camera_index, "ok": self._camera_ok,
                           "fps": round(self._camera_fps, 1), "mean": round(self._camera_mean, 1)},
                "overhead": {"index": self.overhead_index, "ok": self._oh_ok,
                             "fps": round(self._oh_fps, 1), "mean": round(self._oh_mean, 1),
                             "width": self._oh_size[0], "height": self._oh_size[1],
                             "roi": [round(v, 3) for v in self._oh_roi]},
                "sequence": {"running": self._seq_running, "name": self._seq_name},
                "servo": {"active": self._servo["active"], "phase": self._servo["phase"],
                          "err": self._servo["err"], "score": round(self._servo["score"], 2),
                          "iters": self._servo["iters"], "message": self._servo["message"],
                          "gain_pan": round(self._servo["gain_pan"], 1),
                          "gain_tilt": round(self._servo["gain_tilt"], 1)},
                "markers": self._markers[:5],
                "detections": [{k: d[k] for k in ("cls", "conf", "u", "v")} for d in self._detections[:5]],
                "skill": {k: v for k, v in self.skills.status.items()
                          if k in ("phase", "name", "dry_run", "steps", "infer_ms", "message")},
                "record": self.recorder.status(),
            }

    # ------------------------------------------------------------ 一次拿全观测
    def _encode_for_obs(self, cam: str, max_side: int, quality: int):
        """返回 (帧时间戳, base64 JPEG, 宽, 高)；同一帧同一尺寸只编码一次。"""
        pack = self._wrist_pack if cam == "wrist" else self._oh_pack
        if pack is None:
            return None
        img, t, native = pack
        key = (cam, max_side, quality)
        with self._obs_lock:
            hit = self._obs_cache.get(key)
            if hit and hit[0] == t:
                return hit
        h, w = img.shape[:2]
        scale = min(1.0, max_side / max(h, w)) if max_side > 0 else 1.0
        if scale >= 1.0 and quality == 70:
            data, ow, oh = native, w, h        # 相机线程已编码好的原尺寸 JPEG，直接复用
        else:
            if scale < 1.0:
                ow, oh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
            else:
                ow, oh = w, h
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
            if not ok:
                return None
            data = jpg.tobytes()
        out = (t, base64.b64encode(data).decode("ascii"), ow, oh)
        with self._obs_lock:
            self._obs_cache[key] = out
        return out

    def observation(self, cams: list[str], max_side: int = 512, quality: int = 70,
                    since: float = 0.0) -> dict:
        """状态 + 图像打包成一次返回，每样都带采集时间戳。

        since：调用方上一次拿到的帧时间戳；某路相机没有更新的帧时只回元数据不回图，
        省掉重复传输和重复喂给大模型的 token。
        """
        now = time.time()
        with self.lock:
            st = {
                "present": {m: round(float(v), 2) for m, v in self._present.items()},
                "target": {m: round(float(v), 2) for m, v in self._target.items()},
                "present_age_ms": round((now - self._present_t) * 1000, 1) if self._present_t else None,
                "torque": self._torque,
                "speed": round(self._speed, 1),
                "limits": self.limits,
                "moving": any(abs(self._target[m] - self._present[m]) > 1.5 for m in ALL),
                "sequence": self._seq_running,
                "servo": self._servo["active"],
                "camera": {"ok": self._camera_ok, "fps": round(self._camera_fps, 1)},
                "overhead": {"ok": self._oh_ok, "fps": round(self._oh_fps, 1)},
            }
        images, stamps = {}, [self._present_t] if self._present_t else []
        for cam in cams:
            enc = self._encode_for_obs(cam, max_side, quality)
            if enc is None:
                images[cam] = {"ok": False}
                continue
            t, b64, w, h = enc
            stamps.append(t)
            item = {"ok": True, "t": round(t, 3), "age_ms": round((now - t) * 1000, 1),
                    "width": w, "height": h}
            if t > since:
                item["jpeg_b64"] = b64
            else:
                item["unchanged"] = True
            images[cam] = item
        return {
            "t": round(now, 3),
            "state": st,
            "images": images,
            # 状态和各路图像之间最大的时间差：>100 ms 说明观测不同步，别拿来做精细判断
            "skew_ms": round((max(stamps) - min(stamps)) * 1000, 1) if len(stamps) > 1 else 0.0,
            "vision": self.vision_snapshot(),
            "markers": self._markers[:5],
        }

    def close(self):
        try:
            self.recorder.close()          # 未 finalize 的数据集元数据不完整
        except Exception as exc:
            print("[console] recorder close failed:", exc, file=sys.stderr)
        self._stop.set()
        time.sleep(0.2)
        try:
            self.robot.bus.disconnect(disable_torque=False)   # 保持当前目标，手臂不下垂
        except Exception:
            pass
        if self._cap is not None:
            self._cap.release()
        if self._oh_cap is not None:
            self._oh_cap.release()

def create_app(session: ArmSession) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        with open(UI_PATH, "rb") as fh:
            html = fh.read()
        return Response(html, mimetype="text/html",
                        headers={"Cache-Control": "no-store, max-age=0"})

    @app.get("/api/state")
    def state():
        return jsonify(session.state())

    @app.post("/api/target")
    def target():
        body = request.get_json(force=True, silent=True) or {}
        joints = body.get("joints") or {}
        session.set_target({k: float(v) for k, v in joints.items()}, bool(body.get("relative")))
        return jsonify(session.state())

    @app.post("/api/stop")
    def stop():
        session.skills.stop("/api/stop")
        session.recorder.abort_align()
        if session.recorder.active:                    # 遥操作循环每拍都会改目标，必须先关
            session.recorder.discard()
            session.recorder.teleop(False)
        session.stop_sequence()
        session.freeze()
        return jsonify(session.state())

    @app.post("/api/home")
    def home():
        session.skills.stop("回中")
        session.stop_sequence()
        session.go_home()
        return jsonify(session.state())

    @app.post("/api/config")
    def config():
        body = request.get_json(force=True, silent=True) or {}
        if "speed" in body:
            session.set_speed(float(body["speed"]))
        return jsonify(session.state())

    @app.post("/api/torque")
    def torque():
        body = request.get_json(force=True, silent=True) or {}
        session.set_torque(bool(body.get("enabled")))
        return jsonify(session.state())

    @app.post("/api/preset")
    def preset():
        body = request.get_json(force=True, silent=True) or {}
        name = str(body.get("name", "pan"))
        amp = float(body.get("amp", 12))
        try:
            session.preset(name, amp)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        return jsonify(session.state())

    @app.get("/api/vision")
    def vision():
        return jsonify(session.vision_snapshot())

    @app.get("/api/watch")
    def watch():
        """服务端以 hz 采样 N 秒，返回紧凑摘要：一次调用代替逐帧看图。"""
        seconds = max(0.2, min(10.0, float(request.args.get("seconds", 2))))
        hz = max(1.0, min(30.0, float(request.args.get("hz", 10))))
        n = max(1, int(seconds * hz))
        snap = request.args.get("snapshot", "0") in ("1", "true", "yes")
        t0 = time.time()
        motions, moving_frames, last = [], 0, None
        best_jpeg, best_motion = None, -1.0
        for _ in range(n):
            v = session.vision_snapshot()
            motions.append(v["motion"])
            moving_frames += 1 if v["moving"] else 0
            last = v
            if snap and v["motion"] > best_motion and session._jpeg is not None:
                best_jpeg, best_motion = session._jpeg, v["motion"]
            time.sleep(1.0 / hz)
        elapsed = time.time() - t0
        joints = session.state()["present"]
        path = None
        if snap and best_jpeg:
            folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "vision")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, time.strftime("watch_%Y%m%d_%H%M%S") + ".jpg")
            with open(path, "wb") as fh:
                fh.write(best_jpeg)
        return jsonify({
            "seconds": round(elapsed, 2), "hz": hz, "samples": len(motions),
            "motion_max": round(max(motions), 2),
            "motion_mean": round(sum(motions) / len(motions), 2),
            "moving": max(motions) > 3.0,
            "moving_frames": moving_frames,
            "centroid": [last["cx"], last["cy"]] if last else None,
            "brightness": last["bright"] if last else None,
            "camera_fps": round(session._camera_fps, 1),
            "snapshot": path,
            "present": joints,
        })

    @app.get("/api/markers")
    def markers():
        return jsonify({"markers": session._markers})

    @app.post("/api/detect")
    def detect():
        body = request.get_json(force=True, silent=True) or {}
        conf = float(body.get("conf", 0.25))
        cls = classes_in(body.get("cls", "")) or None
        try:
            dets = session.detect_objects(conf, cls)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        path = None
        if body.get("annotate") and session._latest_frame is not None:
            img = session._latest_frame.copy()
            for d in dets[:10]:
                x1, y1, x2, y2 = d["box"]
                cv2.rectangle(img, (x1, y1), (x2, y2), (60, 220, 160), 2)
                cv2.putText(img, f'{d["cls"]} {d["conf"]:.2f}', (x1, max(14, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 160), 1, cv2.LINE_AA)
            folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "outputs", "vision")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, time.strftime("detect_%Y%m%d_%H%M%S") + ".jpg")
            cv2.imwrite(path, img)
        return jsonify({"count": len(dets), "detections": dets[:20], "snapshot": path})

    @app.post("/api/servo")
    def servo():
        body = request.get_json(force=True, silent=True) or {}
        action = (body.get("action") or "start").lower()
        if action == "stop":
            session.stop_servo("手动停止")
            return jsonify(session.state())
        if action == "aim":
            try:
                info = session.aim_at(body.get("source", "marker"), body.get("id"), body.get("cls"))
            except RuntimeError as exc:
                return jsonify({"error": str(exc)}), 409
            return jsonify({"aimed": info, **session.state()})
        session.stop_sequence()
        session.start_servo(float(body.get("u", 0.5)), float(body.get("v", 0.5)))
        return jsonify(session.state())

    @app.get("/api/skills")
    def skills():
        return jsonify({"skills": session.skills.list_skills(), "status": session.skills.status})

    @app.post("/api/skill")
    def skill():
        """{"action":"run","name":"pick_cube","dry_run":true,"max_seconds":10} / {"action":"stop"}"""
        body = request.get_json(force=True, silent=True) or {}
        if (body.get("action") or "run") == "stop":
            session.skills.stop("手动停止")
            return jsonify(session.skills.status)
        if session.recorder.active and not body.get("dry_run"):
            return jsonify({"error": "遥操作/录制进行中，先关掉再运行技能"}), 409
        try:
            st = session.skills.start(str(body.get("name", "")), bool(body.get("dry_run", False)),
                                      body.get("max_seconds"))
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        return jsonify(st)

    @app.route("/api/record", methods=["GET", "POST"])
    def record():
        """示教录制。POST {"action": open|teleop|start|save|discard|close, ...}；GET 看状态。

        open: {"name":"grasp_part","task":"pick up the part","cameras":{"wrist":"wrist"},"fps":30}
        teleop: {"on": true}
        """
        if request.method == "GET":
            return jsonify(session.recorder.status())
        body = request.get_json(force=True, silent=True) or {}
        act = (body.get("action") or "").lower()
        r = session.recorder
        try:
            if act == "open":
                st = r.open(str(body.get("name", "")), str(body.get("task", "")),
                            body.get("cameras"), int(body.get("fps", 30)))
            elif act == "teleop":
                st = r.teleop(bool(body.get("on", True)))
            elif act == "align_leader":
                st = r.align_leader()
            elif act == "start":
                st = r.start()
            elif act == "save":
                st = r.save()
            elif act == "discard":
                st = r.discard()
            elif act == "close":
                st = r.close()
            else:
                return jsonify({"error": f"未知 action {act}"}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        except Exception as exc:
            return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
        return jsonify(st)

    @app.get("/api/observation")
    def observation():
        """一次请求拿全观测：状态 + 腕部/俯视图（可缩放），全部带时间戳。

        ?images=wrist,overhead  &max_side=512  &quality=70  &since=<上次的帧时间戳>
        images=none 只回状态。
        """
        raw = request.args.get("images", "wrist,overhead")
        cams = [c for c in (s.strip() for s in raw.split(",")) if c in ("wrist", "overhead")]
        max_side = max(0, min(1920, int(request.args.get("max_side", 512))))
        quality = max(30, min(95, int(request.args.get("quality", 70))))
        since = float(request.args.get("since", 0) or 0)
        return jsonify(session.observation(cams, max_side, quality, since))

    @app.get("/frame")
    def frame():
        jpg = session._jpeg
        if jpg is None:
            return Response(b"", status=503)
        return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/frame_overhead")
    def frame_overhead():
        jpg = session._oh_jpeg
        if jpg is None:
            return Response(b"", status=503)
        return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/overhead_roi")
    def overhead_roi():
        body = request.get_json(force=True, silent=True) or {}
        roi = body.get("roi")
        if roi is None:
            roi = [body.get("x0"), body.get("y0"), body.get("x1"), body.get("y1")]
        try:
            session.set_overhead_roi(roi)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(session.state())

    @app.get("/video")
    def video():
        def gen():
            while True:
                jpg = session._jpeg
                if jpg is None:
                    time.sleep(0.05)
                    continue
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.03)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM7")
    ap.add_argument("--id", default="so101_follower")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--overhead-camera", type=int, default=1,
                    help="上方俯视相机的索引；负值表示不启用")
    ap.add_argument("--overhead-roi", default=None,
                    help='俯视裁剪框 "x0,y0,x1,y1"（0–1 或百分比）；'
                         '不填则读项目根 overhead_roi.json，再退回 0.20,0.28,0.73,0.89')
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="msmf")
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--speed", type=float, default=35.0, help="默认最大关节速度 deg/s")
    ap.add_argument("--read-hz", type=float, default=30.0,
                    help="Present_Position 读回频率（原来固定 5 Hz）；上限 = 控制频率 30 Hz")
    args = ap.parse_args()

    session = ArmSession(args.port, args.id, args.camera, args.backend, speed=args.speed,
                         overhead_index=args.overhead_camera, overhead_roi=args.overhead_roi,
                         read_hz=args.read_hz)
    session.start()
    app = create_app(session)
    print(f"[console] http://127.0.0.1:{args.http_port}   arm={args.port}  camera={args.camera}"
          f"  overhead={args.overhead_camera}", flush=True)
    try:
        app.run(host="127.0.0.1", port=args.http_port, threaded=True, debug=False)
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
