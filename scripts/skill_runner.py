"""在控制台进程里跑学习到的策略（ACT / SmolVLA / Diffusion …），作为大模型可调用的"技能"。

为什么在控制台进程里跑：控制台独占 COM7 和相机，lerobot-rollout 再开一次串口会冲突；
放在这里，策略的输出和网页滑块、MCP 走同一个 _target，同样受限位夹紧和速度限幅约束。

技能在 E:\\arm\\skills.json 里登记：
{
  "pick_cube": {
    "policy": "E:/arm/weights/act_pick_cube/pretrained_model",   # 本地目录（先用 fetch_policy.py 下载）
    "task": "Pick up a cube and place in the bin",                # 语言条件策略用，ACT 忽略
    "cameras": {"observation.images.wrist": "wrist"},             # 策略图像键 -> wrist | overhead | overhead_full
    "fps": 30, "max_seconds": 20, "speed": 60,
    "dry_run_only": false,                                        # true = 只允许干跑（社区模型、标定没对齐时）
    "overrides": {},                                              # 写进策略 config 的字段（如 vlm_model_name）
    "preprocessor_overrides": {},
    "precondition": {"start_pose": {"joints": {...}, "tol": 8},
                     "centered": {"source": "marker" | "class", "cls": "cup", "tol": 0.1}},
    "success": {"gripper_range": [8, 60]}                         # 结束时夹爪在此区间 = 抓住了东西
  }
}

安全（策略说了不算）：
* 动作先过控制台 _clamp（标定限位留 7°），再由控制环按 speed 限速；
* 单拍动作离实测角超过 jump_abort（默认 30°）→ 立即冻结、判失败（多半是标定/单位不对或画面 OOD）；
* 跟踪残差 > stall_deg（默认 12°）持续 stall_s（默认 1 s）→ 冻结（卡住/碰撞）；
* 超时、/api/stop、MCP stop 都会停；结束后冻结在当前实测位形。
干跑（dry_run）：照常取观测、跑推理，但不写目标，只统计"策略想去哪"，用来先验证社区模型。
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ALL = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SKILLS_PATH = Path(__file__).resolve().parents[1] / "skills.json"


class SkillRunner:
    def __init__(self, session):
        self.s = session
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._loaded: dict[str, tuple] = {}            # policy path -> (policy, pre, post, cfg)
        self.status: dict = {"phase": "idle"}

    # ------------------------------------------------------------- 配置
    @staticmethod
    def load_skills() -> dict:
        if not SKILLS_PATH.exists():
            return {}
        return json.loads(SKILLS_PATH.read_text(encoding="utf-8"))

    def list_skills(self) -> dict:
        out = {}
        for name, sk in self.load_skills().items():
            if name.startswith("_"):
                continue
            out[name] = {"task": sk.get("task", ""), "policy": sk.get("policy"),
                         "cameras": sk.get("cameras", {}), "max_seconds": sk.get("max_seconds", 20),
                         "dry_run_only": bool(sk.get("dry_run_only")),
                         "policy_present": Path(sk.get("policy", "")).exists(),
                         "note": sk.get("note", "")}
        return out

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------- 加载
    def _load_policy(self, sk: dict):
        path = sk["policy"]
        key = json.dumps([path, sk.get("overrides", {}), sk.get("preprocessor_overrides", {})], sort_keys=True)
        if key in self._loaded:
            return self._loaded[key]
        import torch  # noqa: F401  （延迟导入：控制台启动不背 torch/transformers 的导入时间）
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = "cpu"
        for k, v in (sk.get("overrides") or {}).items():
            setattr(cfg, k, v)
        policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        policy.eval()
        pre_over = {"device_processor": {"device": "cpu"}}
        pre_over.update(sk.get("preprocessor_overrides") or {})
        pre, post = make_pre_post_processors(cfg, pretrained_path=path, preprocessor_overrides=pre_over)
        self._loaded = {key: (policy, pre, post, cfg)}   # 只留一个，省内存
        return self._loaded[key]

    # ------------------------------------------------------------- 观测
    def _image(self, source: str, shape) -> np.ndarray | None:
        if source == "wrist":
            pack = self.s._wrist_pack
            img = pack[0] if pack else None
        elif source == "overhead":
            pack = self.s._oh_pack
            img = pack[0] if pack else None
        elif source == "overhead_full":
            img = self.s._oh_frame
        else:
            raise ValueError(f"未知相机来源 {source}")
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)            # lerobot 相机默认 RGB
        if shape is not None and len(shape) == 3:
            h, w = int(shape[1]), int(shape[2])
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img)

    def _observation(self, sk: dict, cfg) -> tuple[dict, dict]:
        with self.s.lock:
            present = {m: float(self.s._present[m]) for m in ALL}
        obs = {"observation.state": np.array([present[m] for m in ALL], dtype=np.float32)}
        feats = getattr(cfg, "input_features", {}) or {}
        for key, source in (sk.get("cameras") or {}).items():
            shape = getattr(feats.get(key), "shape", None)
            img = self._image(source, shape)
            if img is None:
                raise RuntimeError(f"相机 {source} 无图像")
            obs[key] = img
        return obs, present

    # ------------------------------------------------------------- 前置检查
    def _check_pre(self, pre: dict) -> str | None:
        if not pre:
            return None
        sp = pre.get("start_pose")
        if sp:
            tol = float(sp.get("tol", 8))
            with self.s.lock:
                bad = {j: round(self.s._present[j] - v, 1) for j, v in sp["joints"].items()
                       if abs(self.s._present[j] - v) > tol}
            if bad:
                return f"不在起始位形（偏差 {bad}，容差 ±{tol}°）：先移动到 start_pose 再调用"
        c = pre.get("centered")
        if c:
            tol = float(c.get("tol", 0.1))
            if c.get("source", "marker") == "marker":
                ms = self.s._markers
                if not ms:
                    return "腕部画面里没有 ArUco 标记：先 aim_camera"
                u, v = ms[0].get("u", 0.5), ms[0].get("v", 0.5)
            else:
                dets = self.s.detect_objects(float(c.get("conf", 0.3)), [c["cls"]])
                if not dets:
                    return f"腕部画面里没有 {c['cls']}：先 aim_camera"
                u, v = dets[0]["u"], dets[0]["v"]
            if abs(u - 0.5) > tol or abs(v - 0.5) > tol:
                return f"目标不在画面中心（u={u:.2f}, v={v:.2f}，容差 ±{tol}）：先 aim_camera"
        return None

    # ------------------------------------------------------------- 运行
    def start(self, name: str, dry_run: bool = False, max_seconds: float | None = None) -> dict:
        skills = self.load_skills()
        if name not in skills:
            raise RuntimeError(f"没有技能 {name}；可用：{[k for k in skills if not k.startswith('_')]}")
        sk = skills[name]
        if sk.get("dry_run_only") and not dry_run:
            raise RuntimeError(f"技能 {name} 标记为 dry_run_only（标定/画面未验证），只能干跑")
        if not Path(sk.get("policy", "")).exists():
            raise RuntimeError(f"策略目录不存在：{sk.get('policy')}（先用 fetch_policy.py 下载或从 4060 拷回）")
        with self._lock:
            if self.running:
                raise RuntimeError(f"技能 {self.status.get('name')} 正在运行")
            if not dry_run:
                if not self.s._torque:
                    raise RuntimeError("力矩未开启")
                err = self._check_pre(sk.get("precondition") or {})
                if err:
                    raise RuntimeError(err)
            self._cancel.clear()
            self.status = {"phase": "loading", "name": name, "dry_run": dry_run, "t0": time.time(),
                           "steps": 0, "message": "加载策略…"}
            self._thread = threading.Thread(target=self._run, args=(name, sk, dry_run, max_seconds),
                                            daemon=True)
            self._thread.start()
        return dict(self.status)

    def stop(self, reason: str = "手动停止"):
        if self.running:
            self.status["stop_reason"] = reason
            self._cancel.set()

    def _finish(self, phase: str, message: str, **extra):
        self.status.update(phase=phase, message=message, t_end=time.time(), **extra)
        self.status["seconds"] = round(self.status["t_end"] - self.status["t0"], 2)

    def _run(self, name: str, sk: dict, dry_run: bool, max_seconds: float | None):
        from lerobot.common.control_utils import predict_action
        import torch

        prev_speed = self.s._speed
        try:
            t_load = time.perf_counter()
            policy, pre, post, cfg = self._load_policy(sk)
            policy.reset()
            self.status["load_s"] = round(time.perf_counter() - t_load, 2)
        except Exception as exc:
            self._finish("failed", f"加载失败：{type(exc).__name__}: {exc}")
            return

        fps = float(sk.get("fps", 30))
        dt = 1.0 / fps
        limit = float(max_seconds or sk.get("max_seconds", 20))
        jump_abort = float(sk.get("jump_abort", 30))
        stall_deg, stall_s = float(sk.get("stall_deg", 12)), float(sk.get("stall_s", 1.0))
        task = sk.get("task", "")
        device = torch.device("cpu")

        if not dry_run:
            self.s.stop_sequence()
            self.s.stop_servo("技能接管")
            self.s.set_speed(float(sk.get("speed", 60)))

        infer_ms, obs_ms, first_delta, max_delta, path, jumps = [], [], None, {m: 0.0 for m in ALL}, [], []
        stall_since = None
        self.status.update(phase="running", message="运行中")
        t_start = time.time()
        try:
            while not self._cancel.is_set():
                t0 = time.perf_counter()
                if time.time() - t_start > limit:
                    break
                obs, present = self._observation(sk, cfg)
                t_pred = time.perf_counter()
                obs_ms.append((t_pred - t0) * 1000)
                act = predict_action(obs, policy, device, pre, post, use_amp=False,
                                     task=task, robot_type="so101_follower")
                infer_ms.append((time.perf_counter() - t_pred) * 1000)
                vec = act.squeeze(0).float().cpu().numpy().tolist()
                if len(vec) != len(ALL):
                    raise RuntimeError(f"策略输出 {len(vec)} 维，期望 6（{ALL}）")
                goal = dict(zip(ALL, vec))
                delta = {m: goal[m] - present[m] for m in ALL}
                if first_delta is None:
                    first_delta = {m: round(d, 1) for m, d in delta.items()}
                for m in ALL:
                    max_delta[m] = max(max_delta[m], abs(delta[m]))
                if len(path) < 400:
                    path.append([round(v, 1) for v in vec])
                worst = max(ALL, key=lambda m: abs(delta[m]))
                if abs(delta[worst]) > jump_abort and dry_run:
                    # 干跑不中止：记下来继续看，结果里报告第一次越界
                    jumps.append(f"step {self.status['steps']}: {worst} {present[worst]:.1f}->{goal[worst]:.1f}")
                elif abs(delta[worst]) > jump_abort:
                    raise RuntimeError(f"动作跳变：{worst} 要求 {goal[worst]:.1f}°，实测 {present[worst]:.1f}°"
                                       f"（>{jump_abort}°，标定/单位不一致或画面超出训练分布）")
                if not dry_run:
                    self.s.set_target(goal, relative=False)
                    with self.s.lock:
                        err = max(abs(self.s._target[m] - self.s._present[m]) for m in ALL)
                    if err > stall_deg:
                        stall_since = stall_since or time.time()
                        if time.time() - stall_since > stall_s:
                            raise RuntimeError(f"跟踪残差 {err:.1f}° 持续 {stall_s}s：卡住或碰撞")
                    else:
                        stall_since = None
                self.status["steps"] += 1
                self.status["infer_ms"] = round(float(np.mean(infer_ms[-30:])), 1)
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        except Exception as exc:
            if not dry_run:
                self.s.freeze()
                self.s.set_speed(prev_speed)
            self._finish("aborted", str(exc), first_delta=first_delta,
                         max_delta={m: round(v, 1) for m, v in max_delta.items()})
            return

        if not dry_run:
            self.s.freeze()
            self.s.set_speed(prev_speed)
        with self.s.lock:
            grip = float(self.s._present["gripper"])
        succ = None
        rng = (sk.get("success") or {}).get("gripper_range")
        if rng and not dry_run:
            succ = rng[0] <= grip <= rng[1]
        why = self.status.get("stop_reason") if self._cancel.is_set() else "到时"
        slow = [t for t in infer_ms if t > 100]          # 动作块边界上的重推理
        stats = {
            "infer_ms_mean": round(float(np.mean(infer_ms)), 1) if infer_ms else None,
            "infer_ms_max": round(float(np.max(infer_ms)), 1) if infer_ms else None,
            "chunk_infer_ms": round(float(np.median(slow)), 0) if slow else None,
            "infer_ms_median": round(float(np.median(infer_ms)), 1) if infer_ms else None,
            "obs_ms_median": round(float(np.median(obs_ms)), 1) if obs_ms else None,
            "control_hz": round(self.status["steps"] / max(1e-3, time.time() - t_start), 1),
            "chunks": len(slow),
            "jump_violations": jumps[:5], "jump_count": len(jumps),
            "first_delta": first_delta,
            "max_delta": {m: round(v, 1) for m, v in max_delta.items()},
            "gripper_end": round(grip, 1), "success": succ,
        }
        if dry_run:
            stats["action_path_head"] = path[:5]
            stats["action_path_tail"] = path[-5:]
        self._finish("done", f"结束（{why}）", **stats)
