"""示教录制：主臂（COM3）遥操作从臂，用与 skill_runner 完全相同的取图管线写 LeRobot 数据集。

为什么不用 lerobot-record：
* 控制台独占 COM7 和相机，lerobot-record 要先关控制台（而杀进程会让手臂下垂，见 memory/notes/failures.md）；
* 更重要的是**训练和推理必须看到同样的画面**：这里存的腕部图 / 俯视裁剪图，和 run_skill 推理时喂给策略的
  是同一份帧、同样的 BGR->RGB、同样的裁剪框，避免"录的时候一个样、跑的时候另一个样"。

数据集写到 E:\\arm\\datasets\\<name>（标准 LeRobot v3 格式，拷到 4060 直接 lerobot-train）。
旁边写 arm_capture.json，记录相机索引、俯视裁剪框、图像尺寸，推理时可以核对。

接口（arm_console.py 暴露为 /api/record）：
    open(name, task, cameras={"wrist": "wrist"}, fps=30)   新建或续录
    teleop(True/False)                                    主臂跟随开关（录之前先开，摆好起始位）
    align_leader()                                        主臂通电自动走到从臂回中位形（配合 /api/home）
    start() / save() / discard()                          一条示教的开始 / 保存 / 丢弃
    close()                                               收尾（finalize），断开主臂
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ALL = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DATASETS = Path(__file__).resolve().parents[1] / "datasets"
HANDOVER_TOL = 4.0        # 开遥操作后先低速追主臂，所有关节误差 < 4° 才切到跟随速度
HANDOVER_MAX_S = 8.0      # 追不上（例如主臂超出从臂限位被夹紧）最多等 8 s
HANDOVER_SPEED = 30.0     # 实测两臂可差 40°+（lift）/ 88（夹爪），低速追约 3 s
TELEOP_SPEED = 180.0      # 之后基本不限速（控制环每拍仍按此限幅：6°/拍）
LEADER_ALIGN_SPEED = 25.0  # 主臂自动回中的速度 °/s（主臂舵机通电驱动，软件插值，慢一点免得夹手）
LEADER_ALIGN_MAX_S = 15.0


class DemoRecorder:
    def __init__(self, session, leader_port: str = "COM3", leader_id: str = "so101_leader"):
        self.s = session
        self.leader_port, self.leader_id = leader_port, leader_id
        self._leader = None
        self._ds = None
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._teleop = False
        self._teleop_t0 = 0.0
        self._handover = False
        self._recording = False
        self._saving = False
        self._prev_speed = None
        self._aligning = False          # 主臂正在被驱动回中
        self._leader_torque = False     # 主臂当前通着力矩（回中后保持住，开遥操作时才放开）
        self._align_stop = threading.Event()
        self.cfg: dict = {}
        self.stats = {"episodes": 0, "frames": 0, "dropped": 0, "loop_hz": 0.0, "message": ""}

    # ------------------------------------------------------------- 状态
    def status(self) -> dict:
        return {"open": self._ds is not None, "name": self.cfg.get("name"), "task": self.cfg.get("task"),
                "cameras": self.cfg.get("cameras"), "teleop": self._teleop, "handover": self._handover,
                "recording": self._recording, "leader_aligning": self._aligning,
                "leader_torque": self._leader_torque,
                "saving": self._saving, "root": self.cfg.get("root"), **self.stats}

    @property
    def active(self) -> bool:
        return self._teleop or self._recording

    # ------------------------------------------------------------- 图像
    def _grab(self, source: str):
        pack = self.s._wrist_pack if source == "wrist" else self.s._oh_pack
        return None if pack is None else pack[0]

    def _rgb(self, source: str, hw: tuple[int, int]) -> np.ndarray | None:
        img = self._grab(source)
        if img is None:
            return None
        if img.shape[:2] != hw:
            img = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ------------------------------------------------------------- 会话
    def open(self, name: str, task: str, cameras: dict | None = None, fps: int = 30,
             overhead_width: int = 640) -> dict:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        with self._lock:
            if self._ds is not None:
                raise RuntimeError(f"已有打开的录制 {self.cfg['name']}，先 close")
            if not name or any(c in name for c in r'\/:*?"<>| '):
                raise RuntimeError("name 只能用字母数字下划线，如 grasp_part")
            cameras = cameras or {"wrist": "wrist"}
            shapes = {}
            for key, src in cameras.items():
                img = self._grab(src)
                if img is None:
                    raise RuntimeError(f"相机 {src} 还没有画面")
                h, w = img.shape[:2]
                if src == "overhead" and w > overhead_width:          # 俯视图统一缩到固定宽，尺寸整场不变
                    h, w = int(round(h * overhead_width / w)), overhead_width
                shapes[key] = (h, w)
            root = DATASETS / name
            n_cams = len(cameras)
            if (root / "meta" / "info.json").exists():
                ds = LeRobotDataset.resume(repo_id=f"local/{name}", root=root,
                                           image_writer_threads=4 * n_cams)
                info = json.loads((root / "arm_capture.json").read_text(encoding="utf-8"))
                if info.get("cameras") != cameras:
                    raise RuntimeError(f"续录的相机配置 {info.get('cameras')} 与本次 {cameras} 不一致")
                shapes = {k: tuple(v) for k, v in info["shapes"].items()}
                if info.get("overhead_roi") and "overhead" in cameras.values() \
                        and [round(v, 3) for v in self.s._oh_roi] != info["overhead_roi"]:
                    raise RuntimeError(f"俯视裁剪框已变（录制时 {info['overhead_roi']}），续录会混入不同画面")
            else:
                features = {
                    "observation.state": {"dtype": "float32", "shape": (6,), "names": [f"{m}.pos" for m in ALL]},
                    "action": {"dtype": "float32", "shape": (6,), "names": [f"{m}.pos" for m in ALL]},
                }
                for key, (h, w) in shapes.items():
                    features[f"observation.images.{key}"] = {
                        "dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"],
                        "info": {"is_depth_map": False}}
                ds = LeRobotDataset.create(repo_id=f"local/{name}", fps=fps, features=features, root=root,
                                           robot_type="so101_follower", use_videos=True,
                                           image_writer_threads=4 * n_cams)
                (root / "arm_capture.json").write_text(json.dumps({
                    "cameras": cameras, "shapes": {k: list(v) for k, v in shapes.items()},
                    "camera_index": {"wrist": self.s.camera_index, "overhead": self.s.overhead_index},
                    "overhead_roi": [round(v, 3) for v in self.s._oh_roi],
                    "fps": fps, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "note": "图像经 BGR->RGB；俯视图是控制台裁剪框后的画面再缩放到 shapes。推理用 skill_runner 同一管线。",
                }, ensure_ascii=False, indent=2), encoding="utf-8")
            self._ds = ds
            self.cfg = {"name": name, "task": task, "cameras": cameras, "shapes": shapes, "fps": fps,
                        "root": str(root)}
            self.stats.update(episodes=ds.meta.total_episodes, frames=0, dropped=0,
                              message=f"已打开（已有 {ds.meta.total_episodes} 条）")
        return self.status()

    def _connect_leader(self):
        if self._leader is not None:
            return
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        leader = SO101Leader(SO101LeaderConfig(port=self.leader_port, id=self.leader_id))
        leader.connect(calibrate=False)
        if not leader.is_calibrated:
            leader.disconnect()
            raise RuntimeError(f"主臂 {self.leader_id} 没有标定文件")
        self._leader = leader

    # ------------------------------------------------------------- 主臂回中
    def align_leader(self) -> dict:
        """把主臂驱动到从臂的回中位形（home_pose.json），这样两臂起点一致，开遥操作几乎零误差。

        主臂回中后保持力矩不放，直到开遥操作（teleop on）才放开——所以按 t 之前先扶住主臂。
        """
        with self._lock:
            if self._teleop:
                raise RuntimeError("先关遥操作")
            if self._aligning:
                return self.status()
            self._connect_leader()
            target = {m: float(self.s._home[m]) for m in ALL}
            self._aligning = True
            self._align_stop.clear()
            self.stats["message"] = "主臂回中中…手离开主臂"
            self._align_thread = threading.Thread(target=self._align_loop, args=(target,), daemon=True)
            self._align_thread.start()
        return self.status()

    def abort_align(self):
        """急停用：主臂停在当前位置（力矩保持），不再继续走。"""
        self._align_stop.set()
        t = getattr(self, "_align_thread", None)
        if t is not None:
            t.join(timeout=1.0)

    def _align_loop(self, target: dict):
        bus = self._leader.bus
        try:
            cur = {m: float(v) for m, v in bus.sync_read("Present_Position").items() if m in target}
            bus.sync_write("Goal_Position", cur)          # 先把目标设成当前位置，通电时不会跳
            bus.enable_torque()
            self._leader_torque = True
            dt, step = 1 / 30, LEADER_ALIGN_SPEED / 30
            t0 = time.time()
            while not self._align_stop.is_set() and time.time() - t0 < LEADER_ALIGN_MAX_S:
                done = True
                for m in ALL:
                    d = target[m] - cur[m]
                    if abs(d) > step:
                        cur[m] += step if d > 0 else -step
                        done = False
                    else:
                        cur[m] = target[m]
                bus.sync_write("Goal_Position", cur)
                if done:
                    break
                time.sleep(dt)
            time.sleep(0.6)
            pres = bus.sync_read("Present_Position")
            gap = max(abs(float(pres[m]) - target[m]) for m in ALL)
            worst = max(ALL, key=lambda m: abs(float(pres[m]) - target[m]))
            self.stats["leader_gap"] = round(gap, 1)
            self.stats["message"] = (f"主臂已回中（最大误差 {gap:.1f}°，{worst}）。扶住主臂再按 t" if gap < 6 else
                                     f"主臂没完全到位：{worst} 差 {gap:.1f}°（可能被线缆/限位挡住）。扶住主臂再按 t")
        except Exception as exc:
            self.stats["message"] = f"主臂回中失败：{type(exc).__name__}: {exc}"
            self._release_leader()
        finally:
            self._aligning = False

    def _release_leader(self):
        if self._leader is not None and self._leader_torque:
            try:
                self._leader.bus.disable_torque()
            except Exception:
                pass
        self._leader_torque = False

    def teleop(self, on: bool) -> dict:
        with self._lock:
            if on and not self._teleop:
                if self.s.skills.running:
                    raise RuntimeError("技能正在运行，先停")
                if not self.s._torque:
                    raise RuntimeError("从臂力矩未开启")
                if self._aligning:
                    raise RuntimeError("主臂还在回中，等它停下")
                self._connect_leader()
                self._release_leader()                    # 放开主臂力矩，人接手
                self.s.stop_sequence()
                self.s.stop_servo("遥操作接管")
                self._prev_speed = self.s._speed
                self._teleop_t0 = time.time()
                self._handover = True
                self._teleop = True
                self._stop.clear()
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()
            elif not on and self._teleop:
                if self._recording:
                    raise RuntimeError("正在录制，先 save 或 discard")
                self._teleop = False
                self._stop.set()
                if self._thread:
                    self._thread.join(timeout=1.0)
                self.s.freeze()
                with self.s.lock:
                    self.s._speed = self._prev_speed or 35.0
        return self.status()

    def start(self) -> dict:
        with self._lock:
            if self._ds is None:
                raise RuntimeError("先 open")
            if not self._teleop:
                raise RuntimeError("先开遥操作（teleop on），把从臂带到起始位形")
            if self._saving:
                raise RuntimeError("上一条还在编码保存")
            if self._handover:
                raise RuntimeError("从臂还在低速追主臂，等追上再开始（看状态里 handover）")
            if self._ds.has_pending_frames():
                self._ds.clear_episode_buffer()
            self.stats.update(frames=0, dropped=0, message="录制中")
            self._recording = True
        return self.status()

    def discard(self) -> dict:
        with self._lock:
            self._recording = False
            if self._ds is not None:
                self._ds.clear_episode_buffer()
            self.stats.update(frames=0, message="已丢弃")
        return self.status()

    def save(self) -> dict:
        with self._lock:
            if not self._recording:
                raise RuntimeError("没有在录")
            self._recording = False
            n = self.stats["frames"]
            if n < self.cfg["fps"]:
                self._ds.clear_episode_buffer()
                self.stats["message"] = f"太短（{n} 帧），已丢弃"
                return self.status()
            self._saving = True
            self.stats["message"] = f"编码保存 {n} 帧…"
        t0 = time.time()
        try:
            # parallel_encoding 用进程池；Windows 是 spawn，会在子进程里重新导入控制台主模块，不用
            self._ds.save_episode(parallel_encoding=False)
            self.stats["episodes"] = self._ds.meta.total_episodes
            self.stats["message"] = f"已保存第 {self.stats['episodes']} 条（{n} 帧，编码 {time.time() - t0:.1f}s）"
        finally:
            self._saving = False
        return self.status()

    def close(self) -> dict:
        if self._recording:
            self.discard()
        if self._teleop:
            self.teleop(False)
        with self._lock:
            if self._ds is not None:
                self._ds.finalize()
                self.stats["message"] = f"已收尾：{self.cfg['root']}（{self._ds.meta.total_episodes} 条）"
                self._ds = None
            self.abort_align()
            if self._leader is not None:
                self._release_leader()
                try:
                    self._leader.disconnect()
                except Exception:
                    pass
                self._leader = None
        return self.status()

    # ------------------------------------------------------------- 30 Hz 循环
    def _loop(self):
        fps = float(self.cfg.get("fps", 30)) if self.cfg else 30.0
        dt = 1.0 / fps
        t_last = time.perf_counter()
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                raw = self._leader.get_action()
            except Exception as exc:
                self.stats["message"] = f"读主臂失败：{exc}"
                time.sleep(dt)
                continue
            goal = {k.removesuffix(".pos"): float(v) for k, v in raw.items()}
            with self.s.lock:
                self.s._speed = HANDOVER_SPEED if self._handover else TELEOP_SPEED
                self.s._target = self.s._clamp({m: goal[m] for m in ALL})
                commanded = dict(self.s._target)
                present = {m: float(self.s._present[m]) for m in ALL}
            if self._handover:
                gap = max(abs(commanded[m] - present[m]) for m in ALL)
                self.stats["handover_gap"] = round(gap, 1)
                if gap < HANDOVER_TOL or time.time() - self._teleop_t0 > HANDOVER_MAX_S:
                    self._handover = False
                    self.stats["message"] = f"已接管（剩余误差 {gap:.1f}°）"
            if self._recording and not self._saving:
                frame = {"observation.state": np.array([present[m] for m in ALL], np.float32),
                         "action": np.array([commanded[m] for m in ALL], np.float32),
                         "task": self.cfg["task"]}
                ok = True
                for key, src in self.cfg["cameras"].items():
                    img = self._rgb(src, self.cfg["shapes"][key])
                    if img is None:
                        ok = False
                        break
                    frame[f"observation.images.{key}"] = img
                if ok:
                    try:
                        self._ds.add_frame(frame)
                        self.stats["frames"] += 1
                    except Exception as exc:
                        self.stats["message"] = f"写帧失败：{exc}"
                        self._recording = False
                else:
                    self.stats["dropped"] += 1
            now = time.perf_counter()
            inst = 1.0 / max(1e-3, now - t_last)
            self.stats["loop_hz"] = round(inst if self.stats["loop_hz"] <= 0 else
                                          0.9 * self.stats["loop_hz"] + 0.1 * inst, 1)
            t_last = now
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
