"""通用真机免重启连续评测脚本（支持 ACT / Diffusion / SmolVLA / VQ-BeT / Pi0 / GR00T / 远程推理等所有 LeRobot 策略）。

核心特性：
  1. 模型只加载一次、串口和相机只连一次，连续跑 N 轮（如 10 点位 × 2 轮 = 20 次），回合间零等待；
  2. 严格复用 LeRobot 官方 lerobot.rollout 推理管线（与 LeLab 录制完全一致），按策略 config.json 自动适配相机/分辨率/重命名；
  3. 安全闭环：预对齐 Goal_Position 防上电猛甩 → 25°/s 回到 LeLab 悬停起点（home_pose.json）→ 单拍限幅（--max-step）
     → 每轮结束自动平滑回起点 → 急停 Ctrl+C 先原地冻结再由你决定回位/收臂/断电 → 退出前 25°/s 收到折叠休息位再断力矩；
  4. 支持随时空格/回车提前结束本轮、中途改任务指令、作废重测，每轮打分实时写入 E:\\arm\\outputs\\eval\\results.csv；
  5. --record：复用 LeRobot 官方 Sentry 录制管线，每轮逐帧记录关节状态/动作/双相机视频（LeRobotDataset 格式，
     与训练集同 schema，可直接用于失败分析与 DAgger 补数据），并写 eval_labels.jsonl 关联每轮打分；
  6. --stop-on-grasp / --auto-grade：夹爪"先张开再稳定夹持"启发式自动判定抓起，可自动结束本轮、预填打分；
  7. 配套 grasp_skill.py 把抓取封装成可被上层调用的 Skill（固定接口 + 结构化 JSON 结果）。

常用示例：
    # 1) 评测任意本地模型（传 pretrained_model、父目录或 checkpoint 目录都行）
    python E:\\arm\\tools\\eval_loop.py E:\\arm\\weights\\act_v1_grasp_cube

    # 2) 按 10 点位 × 2 轮 = 20 次、每轮最多 15 秒连续评测
    python E:\\arm\\tools\\eval_loop.py E:\\arm\\weights\\act_v1_grasp_cube --episodes 20 --spots 10 --duration 15

    # 3) 运行时覆写策略参数（不改 config.json，如对比 ACT 时间集成 / Diffusion 推理步数）
    python E:\\arm\\tools\\eval_loop.py E:\\arm\\weights\\act_v1_grasp_cube -o n_action_steps=50
    python E:\\arm\\tools\\eval_loop.py E:\\arm\\weights\\act_v1_grasp_cube -o temporal_ensemble_coeff=0.01 -o n_action_steps=1
    python E:\\arm\\tools\\eval_loop.py E:\\arm\\weights\\diff_v1 -o num_inference_steps=10

    # 4) SmolVLA / 多相机映射（会自动读 train_config.json 里的 rename_map，也可用 --rename-map 覆盖）
    python E:\\arm\\tools\\eval_loop.py E:\\arm\\weights\\smolvla_v1 --rename-map wrist=camera2 --rename-map top=camera1

    # 5) 远程 GPU 推理（模型跑在 4060 的 lerobot-policy-server 上，本机只跑控制和打分）
    python E:\\arm\\tools\\eval_loop.py --inference remote --remote-endpoint tcp/100.x.x.x:7447 \\
        --remote-deployment smolvla_grasp --remote-semantics so101-position-v1 --cameras wrist

    # 6) 只检查模型解析/相机映射/配置（不动硬件）
    python E:\\arm\\tools\\eval_loop.py E:\\arm\\weights\\act_v1_grasp_cube --check

    # 7) 全量记录（逐帧关节+动作+双相机视频，LeRobotDataset 格式）+ 自动判定抓起即停 + 预填打分
    python E:\\arm\\tools\\eval_loop.py E:\\arm\\weights\\act_v1_grasp_cube --record --stop-on-grasp --auto-grade

必须在 LeLab / arm_console / teleop.bat 都关掉时运行（串口和相机独占）。人要在臂旁，随时准备 Ctrl+C。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 必须在导入 cv2 / lerobot 之前注入 MSMF OpenCV 与环境变量（兼容 python -I 隔离模式）
MSMF_OPENCV = r"C:\Users\Public\opencv_msmf"
if os.path.isdir(MSMF_OPENCV) and MSMF_OPENCV not in sys.path:
    sys.path.insert(0, MSMF_OPENCV)
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
os.environ.setdefault("LELAB_WINDOWS_CAMERA_BACKEND", "MSMF")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import defaultdict, deque  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import datetime  # noqa: E402
from typing import Any  # noqa: E402

import teleop_demo as td  # noqa: E402
import wiring  # noqa: E402

HOME_POSE_DEFAULT = wiring.LEROBOT_HOME / "saved_configs" / "home_pose.json"
DEFAULT_CSV = REPO_ROOT / "outputs" / "eval" / "results.csv"
DEFAULT_SNAPSHOT_DIR = REPO_ROOT / "outputs" / "eval" / "snapshots"
DEFAULT_RECORD_DIR = REPO_ROOT / "outputs" / "eval" / "records"
LOCAL_SMOLVLM2_DIR = REPO_ROOT / "weights" / "SmolVLM2-500M-Video-Instruct"

HOME_SPEED = 25.0  # °/s，回起点 / 收臂限速
MOVE_FPS = 30.0
STANDARD_UVC_SIZES = {(320, 240), (640, 480), (800, 600), (1280, 720), (1920, 1080)}

CSV_COLUMNS = [
    "timestamp",
    "session_id",
    "model_name",
    "policy_type",
    "checkpoint",
    "inference_mode",
    "overrides",
    "task",
    "trial",
    "spot",
    "round",
    "duration_s",
    "grasped",
    "success",
    "early_stop",
    "gripper_end",
    "cadence",
    "reason",
    "notes",
    "auto_grasp",
    "episode_index",
    "record_repo",
]


# ---------------------------------------------------------------------------
# 1. 模型路径与元数据解析（不依赖具体策略类型）
# ---------------------------------------------------------------------------


def resolve_policy_dir(raw: str) -> Path | None:
    """将用户输入解析为包含 config.json 的本地 pretrained_model 目录；若非本地目录则返回 None（当作 Hub repo_id）。"""
    p = Path(raw).expanduser()
    if not p.exists():
        return None
    p = p.resolve()
    if p.is_file() and p.name == "config.json":
        return p.parent
    if (p / "config.json").is_file():
        return p
    if (p / "pretrained_model" / "config.json").is_file():
        return p / "pretrained_model"
    # 支持直接传训练输出根目录（含 checkpoints/last 或编号最大的 checkpoint）
    ckpt_root = p / "checkpoints"
    if ckpt_root.is_dir():
        last_dir = ckpt_root / "last" / "pretrained_model"
        if (last_dir / "config.json").is_file():
            return last_dir.resolve()
        numbered = []
        for child in ckpt_root.iterdir():
            if child.is_dir() and child.name.isdigit() and (child / "pretrained_model" / "config.json").is_file():
                numbered.append((int(child.name), child / "pretrained_model"))
        if numbered:
            numbered.sort(key=lambda x: x[0])
            return numbered[-1][1].resolve()
    raise FileNotFoundError(
        f"在 {p} 下找不到有效的 LeRobot 模型（未找到 config.json 或 pretrained_model/config.json）"
    )


def read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def infer_default_task(train_cfg: dict[str, Any]) -> str:
    """尝试从 train_config.json 指向的本地数据集读取原始任务描述。"""
    ds_cfg = train_cfg.get("dataset") or {}
    repo_id = str(ds_cfg.get("repo_id") or "")
    if not repo_id:
        return ""
    ds_name = repo_id.split("/")[-1]
    candidates = [
        REPO_ROOT / "datasets" / ds_name / "meta" / "tasks.parquet",
        wiring.LEROBOT_HOME / "local" / ds_name / "meta" / "tasks.parquet",
    ]
    for path in candidates:
        if path.is_file():
            try:
                import pandas as pd

                df = pd.read_parquet(path)
                if len(df) > 0:
                    # LeRobot v3 tasks.parquet 通常把 task 放在 index，也可能在 task 列
                    if "task" in df.columns:
                        return str(df["task"].iloc[0])
                    return str(df.index[0])
            except Exception:
                pass
    return ""


def infer_model_identity(policy_ref: str, policy_dir: Path | None, train_cfg: dict[str, Any]) -> tuple[str, str]:
    """推断易读的 (model_name, checkpoint_label) 用于写入 CSV。"""
    if policy_dir is None:
        return policy_ref, "hub"
    parts = policy_dir.parts
    model_name = policy_dir.name
    ckpt_label = ""
    if policy_dir.name == "pretrained_model" and len(parts) >= 2:
        parent = policy_dir.parent
        if parent.name.isdigit() or parent.name == "last":
            ckpt_label = parent.name
            if parent.parent.name == "checkpoints" and len(parts) >= 4:
                model_name = parent.parent.parent.name
            else:
                model_name = parent.parent.name
        else:
            model_name = parent.name
    if not ckpt_label:
        steps = train_cfg.get("steps")
        if isinstance(steps, int) and steps > 0:
            ckpt_label = f"{steps // 1000}k" if steps % 1000 == 0 else str(steps)
        else:
            ckpt_label = "pretrained_model"
    return model_name, ckpt_label


def parse_rename_map(raw_items: list[str], base_map: dict[str, str] | None = None) -> dict[str, str]:
    """解析相机重命名映射。支持 JSON 字典或简写 `wrist=camera2`（自动补齐 observation.images. 前缀）。"""
    out = dict(base_map or {})
    for item in raw_items:
        text = item.strip()
        if not text:
            continue
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError(f"--rename-map JSON 必须是对象，收到：{text}")
            for k, v in parsed.items():
                out[str(k)] = str(v)
        elif "=" in text:
            src, dst = (s.strip() for s in text.split("=", 1))
            if not src.startswith("observation."):
                src = f"observation.images.{src}"
            if not dst.startswith("observation."):
                dst = f"observation.images.{dst}"
            out[src] = dst
        else:
            raise ValueError(f"无法解析 --rename-map 项 {item!r}，请用 wrist=camera2 或 JSON 格式")
    return out


def parse_kv_pairs(raw_items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"参数必须是 key=value 格式，收到：{item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def build_policy_cli_overrides(
    raw_overrides: list[str],
    cfg_json: dict[str, Any],
    online: bool,
) -> tuple[list[str], list[str]]:
    """构造传给 PreTrainedConfig.from_pretrained 的 cli_overrides，返回 (cli_overrides, auto_notes)。"""
    kv: dict[str, str] = {}
    for item in raw_overrides:
        if "=" not in item:
            raise ValueError(f"--policy-override 必须是 key=value 格式，收到：{item!r}")
        k, v = item.split("=", 1)
        kv[k.strip().lstrip("-")] = v.strip()

    notes: list[str] = []
    # 离线 SmolVLA：若本地存在 SmolVLM2 权重目录且用户未显式指定，则自动切换为本地路径
    if (
        not online
        and cfg_json.get("type") == "smolvla"
        and "vlm_model_name" not in kv
        and str(cfg_json.get("vlm_model_name") or "").endswith("SmolVLM2-500M-Video-Instruct")
        and LOCAL_SMOLVLM2_DIR.is_dir()
    ):
        kv["vlm_model_name"] = str(LOCAL_SMOLVLM2_DIR)
        notes.append(f"自动切换离线 VLM 权重 -> {LOCAL_SMOLVLM2_DIR}")

    cli = [f"--{k}={v}" for k, v in kv.items()]
    return cli, notes


# ---------------------------------------------------------------------------
# 2. 相机解析与自适应缩放（任意模型输入分辨率都能安全打开 UVC 相机）
# ---------------------------------------------------------------------------


@dataclass
class CameraPlan:
    phys_name: str  # 物理相机名（如 wrist / top）
    policy_key: str  # 策略期望的键（如 observation.images.wrist / observation.images.camera2）
    index: int
    capture_hw: tuple[int, int]  # 实际从 OpenCV 打开的 (H, W)
    target_hw: tuple[int, int] | None  # 若需缩放给策略，则为 (H, W)；否则 None
    fps: int = 30
    rotation: int = 0


def plan_cameras(
    policy_cfg: Any | None,
    rename_map: dict[str, str],
    detected_cams: dict[str, int],
    profile: dict[str, Any],
    manual_cams: dict[str, int],
    explicit_cam_names: list[str],
    fps: int,
    cam_size_override: tuple[int, int] | None = None,
) -> list[CameraPlan]:
    """根据策略的 input_features + rename_map + 物理检测结果，生成相机打开与可选缩放方案。"""
    profile_by_name = {c.get("name"): c for c in (profile.get("cameras") or []) if isinstance(c, dict)}
    avail = dict(detected_cams)
    avail.update(manual_cams)

    # 反向映射：policy_key -> physical_key
    rev_rename = {dst: src for src, dst in rename_map.items()}

    # 收集策略要求的视觉输入：{policy_key: (H, W) or None}
    wanted: dict[str, tuple[int, int] | None] = {}
    if policy_cfg is not None:
        feats = getattr(policy_cfg, "input_features", None) or {}
        for key, feat in feats.items():
            ftype = feat.type.name if hasattr(feat.type, "name") else str(feat.type)
            if ftype.upper() == "VISUAL":
                shape = getattr(feat, "shape", None) or ()
                hw = (int(shape[1]), int(shape[2])) if len(shape) == 3 else None
                wanted[key] = hw
    elif explicit_cam_names:
        for name in explicit_cam_names:
            key = name if name.startswith("observation.images.") else f"observation.images.{name}"
            wanted[key] = None
    else:
        # 远程推理且未指定 --cameras：默认打开 profile 里配置的全部相机
        for name in profile_by_name:
            wanted[f"observation.images.{name}"] = None

    # 策略若自带图像缩放（如 SmolVLA 的 resize_imgs_with_padding），无需前置强行缩放
    has_builtin_resize = bool(getattr(policy_cfg, "resize_imgs_with_padding", None)) if policy_cfg is not None else False
    empty_cams = int(getattr(policy_cfg, "empty_cameras", 0) or 0) if policy_cfg is not None else 0

    plans: list[CameraPlan] = []
    missing: list[str] = []
    for policy_key, policy_hw in wanted.items():
        phys_key = rev_rename.get(policy_key, policy_key)
        phys_name = phys_key.removeprefix("observation.images.")

        # 若物理相机在 rename_map 里显式出现但实际未插，或未在 rename_map 且没找到：
        if phys_name not in avail:
            # 若已有显式 rename_map 且此 policy_key 没被任何物理相机映射（例如 SmolVLA 多余的 camera3），允许跳过
            if rename_map and policy_key not in rev_rename:
                continue
            missing.append(f"{phys_name}（对应策略输入 {policy_key}）")
            continue

        pinfo = profile_by_name.get(phys_name, {})
        native_w = int(pinfo.get("width") or 640)
        native_h = int(pinfo.get("height") or 480)
        rotation = int(pinfo.get("rotation") or 0)

        if cam_size_override is not None:
            cap_w, cap_h = cam_size_override
        elif policy_hw is not None and (policy_hw[1], policy_hw[0]) in STANDARD_UVC_SIZES:
            cap_h, cap_w = policy_hw
        else:
            cap_h, cap_w = native_h, native_w

        target_hw = None
        if policy_hw is not None and (cap_h, cap_w) != policy_hw and not has_builtin_resize:
            target_hw = policy_hw

        plans.append(
            CameraPlan(
                phys_name=phys_name,
                policy_key=policy_key,
                index=avail[phys_name],
                capture_hw=(cap_h, cap_w),
                target_hw=target_hw,
                fps=fps,
                rotation=rotation,
            )
        )

    if missing and len(missing) > empty_cams:
        raise RuntimeError(
            "找不到策略需要的物理相机：\n  - "
            + "\n  - ".join(missing)
            + f"\n当前检测到的相机：{avail}；可通过 --rename-map 映射或 --cam name=index 手动指定。"
        )
    return plans


def make_observation_processor(plans: list[CameraPlan]):
    """若任意相机需要缩放至策略目标分辨率，构造前置观察缩放步骤；否则返回 None 使用 LeRobot 默认管线。"""
    resize_map = {p.phys_name: p.target_hw for p in plans if p.target_hw is not None}
    if not resize_map:
        return None

    import cv2
    import numpy as np
    from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
    from lerobot.processor import ObservationProcessorStep, RobotProcessorPipeline

    class ResizeCamerasStep(ObservationProcessorStep):
        def __init__(self, targets: dict[str, tuple[int, int]]):
            self.targets = targets

        def observation(self, observation: dict[str, Any]) -> dict[str, Any]:
            out = dict(observation)
            for name, (h, w) in self.targets.items():
                img = out.get(name)
                if isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[:2] != (h, w):
                    out[name] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            return out

        def transform_features(
            self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
        ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
            # 同步声明缩放后的分辨率，保证 --record 的数据集 schema 与实际帧一致
            obs_feats = features.get(PipelineFeatureType.OBSERVATION, {})
            for name, (h, w) in self.targets.items():
                for key in (name, f"observation.images.{name}"):
                    feat = obs_feats.get(key)
                    if isinstance(feat, tuple) and len(feat) == 3:
                        obs_feats[key] = (h, w, feat[2])
                    elif isinstance(feat, PolicyFeature) and feat.type == FeatureType.VISUAL:
                        obs_feats[key] = PolicyFeature(type=feat.type, shape=(3, h, w))
            return features

    return RobotProcessorPipeline(steps=[ResizeCamerasStep(resize_map)])


# ---------------------------------------------------------------------------
# 3. 安全运动控制与硬件预检查
# ---------------------------------------------------------------------------


def preflight_align_follower(port: str, robot_id: str) -> None:
    """在 RolloutContext 连接前，先对齐舵机标定并把 Goal_Position 设成当前位置，防止开力矩瞬间猛甩。"""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    f = SO101Follower(SO101FollowerConfig(port=port, id=robot_id))
    td.retry("从臂预连接", f.bus.connect)
    try:
        if not f.is_calibrated:
            print("  从臂舵机标定与本地文件不一致，正在安全写回标定文件…")
            td.retry("从臂断力矩", f.bus.disable_torque)
            td.retry("从臂写标定", lambda: f.bus.write_calibration(f.calibration))
            time.sleep(0.2)
        td.retry("从臂预对齐目标位", lambda: f.bus.sync_write("Goal_Position", td.read_pos(f.bus)))
    finally:
        f.bus.disconnect(disable_torque=False)


def read_robot_joints(robot_wrapper: Any) -> dict[str, float]:
    obs = robot_wrapper.get_observation()
    return {j: float(obs[f"{j}.pos"]) for j in td.JOINTS if f"{j}.pos" in obs}


def smooth_move_joints(
    robot_wrapper: Any,
    target: dict[str, float],
    speed_deg_s: float = HOME_SPEED,
    label: str = "移动",
    abort_flag: threading.Event | None = None,
) -> bool:
    """通过已连接的 robot_wrapper 以固定角速度平滑插值到目标关节位形。返回 True=到位，False=被中断。"""
    cur = read_robot_joints(robot_wrapper)
    goal = {j: float(target.get(j, cur[j])) for j in cur}
    gap = max((abs(goal[j] - cur[j]) for j in cur), default=0.0)
    if gap < 0.8:
        return True
    print(f"{label}（{speed_deg_s:.0f}°/s，最大差 {gap:.1f}°，约 {gap / speed_deg_s:.1f}s）…")
    step_limit = speed_deg_s / MOVE_FPS
    period = 1.0 / MOVE_FPS
    try:
        while True:
            if abort_flag is not None and abort_flag.is_set():
                return False
            t0 = time.perf_counter()
            rem = td.step_towards(cur, goal, step_limit)
            robot_wrapper.send_action({f"{j}.pos": cur[j] for j in cur})
            if rem <= 0.5:
                break
            dt = time.perf_counter() - t0
            if dt < period:
                time.sleep(period - dt)
        robot_wrapper.send_action({f"{j}.pos": goal[j] for j in goal})
        time.sleep(0.4)
        return True
    except KeyboardInterrupt:
        print(f"\n  {label}被 Ctrl+C 中断")
        return False


def save_snapshot(robot_wrapper: Any, out_path: Path, cam_names: list[str]) -> None:
    """在非推理期间抓拍一帧相机拼接图留档（不影响控制频率）。"""
    import cv2
    import numpy as np

    obs = robot_wrapper.get_observation()
    imgs = []
    for name in cam_names:
        frame = obs.get(name)
        if isinstance(frame, np.ndarray) and frame.ndim == 3:
            imgs.append(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if not imgs:
        return
    if len(imgs) > 1:
        h = min(im.shape[0] for im in imgs)
        imgs = [cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)) for im in imgs]
        canvas = np.hstack(imgs)
    else:
        canvas = imgs[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


# ---------------------------------------------------------------------------
# 3b. 零开销观测缓存 + 抓取自动判定 + 共用回合控制
# ---------------------------------------------------------------------------


class ObservationTap:
    """挂在 robot_wrapper.get_observation 上的观测缓存：只存最新一帧的引用，不额外读硬件。

    控制线程每拍照常取观测；主线程随时读 latest_obs 做抓取判定，不占串口、不拖节拍。
    """

    def __init__(self, wrapper: Any):
        self._wrapper = wrapper
        self.latest_obs: dict[str, Any] | None = None
        self.latest_time: float = 0.0
        self._orig = wrapper.get_observation

        def tapped() -> dict[str, Any]:
            obs = self._orig()
            self.latest_obs = obs
            self.latest_time = time.monotonic()
            return obs

        wrapper.get_observation = tapped

    def joints(self) -> tuple[float, dict[str, float]]:
        obs = self.latest_obs
        if not obs:
            return 0.0, {}
        return self.latest_time, {j: float(obs[f"{j}.pos"]) for j in td.JOINTS if f"{j}.pos" in obs}

    def detach(self) -> None:
        try:
            del self._wrapper.get_observation  # 恢复类上的原方法
        except AttributeError:
            pass


class GraspDetector:
    """夹爪"先张开 → 收拢到夹持带 → 稳定保持"启发式判定是否夹住物体。

    - 必须先看到夹爪张开到 open_min 以上（排除起点本来就半闭的误判）；
    - 之后收拢进 [band_lo, band_hi]：全闭（< band_lo）视为夹空，过开（> band_hi）视为没夹住；
    - 在带内持续 hold_s 秒且波动 <= stable_tol 才判"稳定夹持"。
    阈值按 SO101 夹爪 0-100 归一化量程，可用 CLI 覆写；建议用 --record 的数据回归校准。
    """

    def __init__(self, open_min: float, band_lo: float, band_hi: float, hold_s: float, stable_tol: float):
        self.open_min = open_min
        self.band_lo = band_lo
        self.band_hi = band_hi
        self.hold_s = hold_s
        self.stable_tol = stable_tol
        self.reset()

    def reset(self) -> None:
        self.opened = False
        self.grasped = False
        self._window: deque[tuple[float, float]] = deque()
        self._last_t = -1.0

    def feed(self, t: float, gripper: float) -> bool:
        if t <= self._last_t:  # 同一帧观测被重复轮询，跳过
            return self.grasped
        self._last_t = t
        if self.grasped:
            return True
        if gripper >= self.open_min:
            self.opened = True
            self._window.clear()
            return False
        if self.opened and self.band_lo <= gripper <= self.band_hi:
            self._window.append((t, gripper))
            while self._window and self._window[0][0] < t - self.hold_s:
                self._window.popleft()
            if len(self._window) >= max(3, int(self.hold_s * 5)):
                vals = [g for _, g in self._window]
                span = self._window[-1][0] - self._window[0][0]
                if span >= self.hold_s * 0.9 and max(vals) - min(vals) <= self.stable_tol:
                    self.grasped = True
        else:
            self._window.clear()
        return self.grasped


@dataclass
class SegmentResult:
    duration_s: float
    early_stop: str  # timeout / manual / auto_grasp / estop
    grasped: bool
    gripper_end: float | None
    emergency: bool = False


def run_segment_poll(
    controller: Any,
    state: "ControllerState",
    tap: ObservationTap,
    detector: GraspDetector,
    duration: float,
    stop_on_grasp: bool,
    show_progress: bool = True,
) -> SegmentResult:
    """阻塞轮询直到本回合结束：空格提前结束 / 自动判定抓起即停 / Ctrl+C 急停冻结。"""
    t0 = time.perf_counter()
    # 只采本回合开始后的观测：回起点阶段的夹爪过渡（上一轮结束值→home）会扫过张开带，
    # 若喂给判定器会造成"开局即夹持"误报。用单调时钟门控丢弃段起始前的陈旧帧。
    t_start_mono = time.monotonic()
    early_stop = "timeout"
    emergency = False
    try:
        while not state.segment_ended.is_set():
            elapsed = time.perf_counter() - t0
            if show_progress:
                sys.stdout.write(
                    f"\r  ▶ 运行中 {elapsed:5.1f}s / {duration:.0f}s  [空格/回车=提前结束本轮 | Ctrl+C=急停]   "
                )
                sys.stdout.flush()
            t_obs, joints = tap.joints()
            if "gripper" in joints and t_obs >= t_start_mono:
                detector.feed(t_obs, joints["gripper"])
            if stop_on_grasp and detector.grasped:
                early_stop = "auto_grasp"
                controller._segment_stop.set()
                break
            hit = poll_early_stop_key()
            if hit == "manual":
                early_stop = "manual"
                controller._segment_stop.set()
                break
            state.segment_ended.wait(timeout=0.05)
    except KeyboardInterrupt:
        emergency = True
        early_stop = "estop"
        controller._segment_stop.set()
        controller._ctx.policy.inference.pause()
        print("\n  ⚠ 已急停！机械臂正在原地保持位姿。")

    duration_s = time.perf_counter() - t0
    wait_deadline = time.perf_counter() + 5.0
    while controller.running and time.perf_counter() < wait_deadline:
        time.sleep(0.05)
    if show_progress:
        sys.stdout.write("\r" + " " * 78 + "\r")
        sys.stdout.flush()

    gripper_end: float | None = None
    _, joints = tap.joints()
    if "gripper" in joints:
        gripper_end = joints["gripper"]
    else:
        try:
            gripper_end = read_robot_joints(controller._ctx.hardware.robot_wrapper).get("gripper")
        except Exception:
            pass
    return SegmentResult(duration_s, early_stop, detector.grasped, gripper_end, emergency)


def wait_reset_home(controller: Any, state: "ControllerState", current_task: str) -> bool:
    """请求回起点并等待完成；若用户改过任务词，reset 后再同步回去。"""
    state.reset_done.clear()
    controller.reset()
    if current_task != controller.initial_task:
        controller.set_task(current_task)
    while not state.reset_done.wait(timeout=0.1):
        if state.failed.is_set() or state.stopped.is_set():
            return False
    if not state.reset_ok:
        print("  ⚠ 回起点未完全到位，请检查机械臂状态！")
    return state.reset_ok


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 4. CSV 持久化与实时统计
# ---------------------------------------------------------------------------


@dataclass
class TrialRecord:
    timestamp: str
    session_id: str
    model_name: str
    policy_type: str
    checkpoint: str
    inference_mode: str
    overrides: str
    task: str
    trial: int
    spot: int
    round_num: int
    duration_s: float
    grasped: int
    success: int
    early_stop: str
    gripper_end: float | None
    cadence: str
    reason: str
    notes: str
    auto_grasp: int = 0
    episode_index: int | None = None
    record_repo: str = ""

    def to_row(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "session_id": self.session_id,
            "model_name": self.model_name,
            "policy_type": self.policy_type,
            "checkpoint": self.checkpoint,
            "inference_mode": self.inference_mode,
            "overrides": self.overrides,
            "task": self.task,
            "trial": self.trial,
            "spot": self.spot,
            "round": self.round_num,
            "duration_s": f"{self.duration_s:.2f}",
            "grasped": self.grasped,
            "success": self.success,
            "early_stop": self.early_stop,
            "gripper_end": "" if self.gripper_end is None else f"{self.gripper_end:.1f}",
            "cadence": self.cadence,
            "reason": self.reason,
            "notes": self.notes,
            "auto_grasp": self.auto_grasp,
            "episode_index": "" if self.episode_index is None else self.episode_index,
            "record_repo": self.record_repo,
        }


def append_csv(csv_path: Path, rec: TrialRecord) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # 旧版表头自动迁移：补齐新增列，历史行新列留空
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
            if header != CSV_COLUMNS:
                rows = list(reader)
                idx = {name: i for i, name in enumerate(header)}
                with csv_path.open("w", encoding="utf-8-sig", newline="") as out:
                    writer = csv.writer(out)
                    writer.writerow(CSV_COLUMNS)
                    for row in rows:
                        writer.writerow([row[idx[c]] if c in idx and idx[c] < len(row) else "" for c in CSV_COLUMNS])
    need_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if need_header:
            writer.writeheader()
        writer.writerow(rec.to_row())


def format_running_stats(records: list[TrialRecord]) -> str:
    n = len(records)
    if n == 0:
        return "尚无记录"
    g = sum(r.grasped for r in records)
    s = sum(r.success for r in records)
    avg_t = sum(r.duration_s for r in records) / n
    return f"累计 {n} 轮 | 抓取 {g}/{n} ({100 * g / n:.1f}%) | 成功 {s}/{n} ({100 * s / n:.1f}%) | 平均耗时 {avg_t:.1f}s"


def print_session_summary(records: list[TrialRecord], csv_path: Path) -> None:
    print("\n" + "=" * 66)
    print(f"评测汇总：{format_running_stats(records)}")
    if records:
        by_spot: dict[int, list[TrialRecord]] = defaultdict(list)
        for r in records:
            by_spot[r.spot].append(r)
        if len(by_spot) > 1:
            print("\n各点位明细：")
            print(f"  {'点位':>4s}  {'轮数':>4s}  {'抓起':>8s}  {'成功':>8s}  {'均时(s)':>7s}")
            for spot in sorted(by_spot):
                rs = by_spot[spot]
                g = sum(x.grasped for x in rs)
                s = sum(x.success for x in rs)
                t = sum(x.duration_s for x in rs) / len(rs)
                print(f"  {spot:>4d}  {len(rs):>4d}  {g}/{len(rs):<6d}  {s}/{len(rs):<6d}  {t:>7.1f}")
        reasons: dict[str, int] = defaultdict(int)
        for r in records:
            if not r.success and r.reason:
                reasons[r.reason] += 1
        if reasons:
            top = ", ".join(f"{k}×{v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1]))
            print(f"\n失败原因分布：{top}")
        print(f"\n结果已追加写入：{csv_path}")
    print("=" * 66)


# ---------------------------------------------------------------------------
# 5. 终端按键监测（支持在运行回合时按空格/回车提前结束本轮，不退出程序）
# ---------------------------------------------------------------------------


def poll_early_stop_key() -> str | None:
    """非阻塞检测 Windows 控制台按键。空格/回车返回 'key'，Ctrl+C 抛出 KeyboardInterrupt。"""
    if os.name != "nt" or not sys.stdin.isatty():
        return None
    import msvcrt

    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch == "\x03":  # Ctrl+C
            raise KeyboardInterrupt
        if ch in (" ", "\r", "\n"):
            return "manual"
        # 跳过方向键/功能键的第二字节
        if ch in ("\x00", "\xe0") and msvcrt.kbhit():
            msvcrt.getwch()
    return None


def flush_console_keys() -> None:
    if os.name != "nt" or not sys.stdin.isatty():
        return
    import msvcrt

    while msvcrt.kbhit():
        msvcrt.getwch()


def parse_grade_input(raw: str) -> tuple[str, int, int, str]:
    """解析打分输入，返回 (action, grasped, success, reason)。action ∈ {'save', 'discard', 'quit', 'invalid'}。"""
    text = raw.strip()
    if not text:
        return "invalid", 0, 0, ""
    parts = text.split(maxsplit=1)
    code = parts[0].lower()
    reason = parts[1].strip() if len(parts) > 1 else ""
    if code in ("1", "y", "s", "ok", "pass"):
        return "save", 1, 1, reason
    if code in ("2", "g", "grasp", "half"):
        return "save", 1, 0, reason or "抓起未放进"
    if code in ("3", "n", "f", "fail", "0"):
        return "save", 0, 0, reason
    if code in ("d", "redo", "discard"):
        return "discard", 0, 0, ""
    if code in ("q", "quit", "exit"):
        return "quit", 0, 0, ""
    return "invalid", 0, 0, ""


# ---------------------------------------------------------------------------
# 6. 核心连续评测运行器（基于 LeRobot RolloutController）
# ---------------------------------------------------------------------------


@dataclass
class ControllerState:
    segment_started: threading.Event = field(default_factory=threading.Event)
    segment_ended: threading.Event = field(default_factory=threading.Event)
    reset_done: threading.Event = field(default_factory=threading.Event)
    reset_ok: bool = True
    failed: threading.Event = field(default_factory=threading.Event)
    stopped: threading.Event = field(default_factory=threading.Event)
    last_cadence: str = ""


def build_rollout_config(args: argparse.Namespace, port: str, plans: list[CameraPlan], policy_cfg: Any | None,
                         rename_map: dict[str, str], task: str, device: str | None,
                         dataset_cfg: Any | None = None) -> Any:
    """装配标准 LeRobot RolloutConfig（兼容所有策略与 sync / rtc / remote 三种推理后端）。

    dataset_cfg 非空时启用官方 Sentry 录制策略：每帧关节/动作/相机写入 LeRobotDataset，
    每个回合（segment）结束自动保存为一个 episode，流式编码不阻塞控制节拍。
    """
    from lerobot.cameras.configs import Cv2Backends, Cv2Rotation
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.inference import RemoteInferenceConfig, RTCInferenceConfig, SyncInferenceConfig
    from lerobot.policies import RTCConfig
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.rollout.configs import BaseStrategyConfig, RolloutConfig, SentryStrategyConfig

    rot_map = {
        0: Cv2Rotation.NO_ROTATION,
        90: Cv2Rotation.ROTATE_90,
        180: Cv2Rotation.ROTATE_180,
        270: Cv2Rotation.ROTATE_270,
        -90: Cv2Rotation.ROTATE_270,
    }
    cam_configs = {}
    for p in plans:
        cam_configs[p.phys_name] = OpenCVCameraConfig(
            index_or_path=p.index,
            fps=p.fps,
            width=p.capture_hw[1],
            height=p.capture_hw[0],
            rotation=rot_map.get(p.rotation, Cv2Rotation.NO_ROTATION),
            backend=Cv2Backends.MSMF,
        )

    robot_cfg = SO101FollowerConfig(
        port=port,
        id=args.robot_id,
        cameras=cam_configs,
        max_relative_target=args.max_step if args.max_step > 0 else None,
        disable_torque_on_disconnect=False,  # 由本脚本统一收臂后再安全断电
    )

    inf_mode = args.inference
    if inf_mode == "auto":
        needs_rtc = policy_cfg is not None and (
            bool(getattr(policy_cfg, "use_relative_actions", False)) or getattr(policy_cfg, "type", "") == "groot"
        )
        inf_mode = "rtc" if needs_rtc else "sync"

    if inf_mode == "sync":
        inf_cfg = SyncInferenceConfig()
    elif inf_mode == "rtc":
        horizon = args.rtc_horizon
        if horizon is None and policy_cfg is not None:
            horizon = int(getattr(policy_cfg, "n_action_steps", 0) or 16)
        rtc_cfg = RTCConfig(enabled=True, execution_horizon=horizon or 16)
        inf_cfg = RTCInferenceConfig(rtc=rtc_cfg, queue_threshold=args.rtc_queue_threshold)
    elif inf_mode == "remote":
        inf_cfg = RemoteInferenceConfig(
            endpoint=args.remote_endpoint,
            deployment=args.remote_deployment,
            semantics=args.remote_semantics,
            mode=args.remote_mode,
            encoding=args.remote_encoding,
        )
    else:
        raise ValueError(f"不支持的推理模式：{inf_mode}")

    is_remote = inf_mode == "remote"
    return RolloutConfig(
        robot=robot_cfg,
        policy=None if is_remote else policy_cfg,
        strategy=SentryStrategyConfig() if dataset_cfg is not None else BaseStrategyConfig(),
        dataset=dataset_cfg,
        inference=inf_cfg,
        fps=float(args.fps),
        duration=float(args.duration),
        interactive=True,
        device=None if is_remote else device,
        task=task,
        rename_map=rename_map,
        return_to_initial_position=False,  # 收尾动作由本脚本精确控制（回中 / 收臂 / 急停）
        play_sounds=False,
    )


def run_eval_session(
    args: argparse.Namespace,
    ctx: Any,
    strategy: Any,
    home_pose: dict[str, float] | None,
    plans: list[CameraPlan],
    meta: dict[str, str],
    session_id: str,
    record_info: dict[str, Any] | None = None,
) -> int:
    """在已建立的 RolloutContext 上运行免重启连续评测主循环。

    record_info 非空时（--record）：每轮对应数据集里一个 episode，
    打分/作废/中断都会写入 <数据集>.labels.jsonl，供失败分析与筛选重训。
    """
    from lerobot.rollout import RolloutController, RolloutEvent

    state = ControllerState()
    cam_names = [p.phys_name for p in plans]
    tap = ObservationTap(ctx.hardware.robot_wrapper)
    band_lo, band_hi = (float(x) for x in str(args.grasp_hold_band).split(","))
    detector = GraspDetector(args.grasp_open_min, band_lo, band_hi, args.grasp_hold_s, args.grasp_stable_tol)
    dataset = ctx.data.dataset if record_info is not None else None
    labels_path: Path | None = Path(record_info["labels_path"]) if record_info is not None else None
    record_repo = record_info["repo_id"] if record_info is not None else ""

    def on_event(event: RolloutEvent, payload: Any = None) -> None:
        if event is RolloutEvent.SEGMENT_STARTED:
            state.segment_ended.clear()
            state.segment_started.set()
        elif event is RolloutEvent.SEGMENT_ENDED:
            state.segment_ended.set()
        elif event is RolloutEvent.RESET_DONE:
            state.reset_ok = True
            state.reset_done.set()
        elif event in (RolloutEvent.RESET_FAILED, RolloutEvent.RESET_SKIPPED):
            state.reset_ok = False
            state.reset_done.set()
        elif event in (RolloutEvent.ENGINE_FAILED, RolloutEvent.STRATEGY_FAILED):
            state.failed.set()
            state.segment_ended.set()
            state.reset_done.set()
        elif event is RolloutEvent.STOPPED:
            state.stopped.set()
            state.segment_ended.set()
            state.reset_done.set()

    def on_cadence(msg: str) -> None:
        flat = " ".join(msg.strip().split())
        parts = []
        m_hz = re.search(r"effective cadence:\s*([0-9.]+ Hz)", flat)
        if m_hz:
            parts.append(m_hz.group(1))
        m_inf = re.search(r"infer\s+mean\s+([0-9.]+ ms)\s*·\s*worst\s+([0-9.]+ ms)", flat)
        if m_inf:
            parts.append(f"infer mean {m_inf.group(1)} / worst {m_inf.group(2)}")
        m_over = re.search(r"over the [^:]+:\s*([0-9]+/[0-9]+ \([^)]+\))", flat)
        if m_over:
            parts.append(f"over-budget {m_over.group(1)}")
        state.last_cadence = " | ".join(parts) if parts else flat[:160]

    ctx.runtime.cadence_report = on_cadence

    # 先平滑移到录制时的悬停起点，并把它登记成 RolloutController 的 initial_position
    if home_pose is not None:
        ok = smooth_move_joints(ctx.hardware.robot_wrapper, home_pose, HOME_SPEED, label="回悬停起点")
        if not ok:
            print("回起点被中断，取消评测。")
            return 1
        ctx.hardware.initial_position = {f"{j}.pos": float(home_pose[j]) for j in td.JOINTS}
    else:
        print("已启用 --no-home：将以当前机械臂姿态作为每轮回退起点。")

    strategy.setup(ctx)
    controller = RolloutController(strategy, ctx, on_event=on_event)
    serve_thread = threading.Thread(target=controller.serve, name="eval-rollout-serve", daemon=True)
    serve_thread.start()

    csv_path = Path(args.csv)
    records: list[TrialRecord] = []
    current_task = meta["task"]
    spots = max(1, int(args.spots))
    total_episodes = int(args.episodes)  # 0 = 不限轮数
    trial_idx = 0
    spot_override: int | None = None
    cut_torque_now = False
    should_park = not args.no_park
    pending_label: dict[str, Any] | None = None

    def flush_pending(disposition: str, grasped: int = 0, success: int = 0, reason: str = "") -> None:
        nonlocal pending_label
        if pending_label is not None and labels_path is not None:
            pending_label.update(
                disposition=disposition, grasped=grasped, success=success,
                reason=reason, discarded=(disposition != "save"),
            )
            append_jsonl(labels_path, pending_label)
        pending_label = None

    print("\n" + "=" * 66)
    print(f"模型：{meta['model_name']}（type={meta['policy_type']}，ckpt={meta['checkpoint']}，mode={meta['inference_mode']}）")
    print(f"任务：{current_task or '（空，视觉/状态驱动）'}")
    print(f"计划：{'不限轮数' if total_episodes == 0 else f'共 {total_episodes} 轮'} | {spots} 个点位循环 | 每轮上限 {args.duration:.0f}s | CSV：{csv_path}")
    if record_info is not None:
        print(f"全量记录：{record_info['root']}（每轮一个 episode，标签 {Path(record_info['labels_path']).name}）")
    if args.stop_on_grasp or args.auto_grade:
        print(f"自动判定：张开≥{args.grasp_open_min:g} → 夹持带[{band_lo:g},{band_hi:g}] 稳定{args.grasp_hold_s:g}s"
              + ("（抓起即停）" if args.stop_on_grasp else "") + ("（预填打分）" if args.auto_grade else ""))
    print("=" * 66)

    def reset_home() -> bool:
        return wait_reset_home(controller, state, current_task)

    try:
        while total_episodes == 0 or trial_idx < total_episodes:
            if state.failed.is_set():
                print("\n❌ 推理引擎或硬件发生异常：\n" + (controller.failure_traceback or ""))
                break

            next_trial = trial_idx + 1
            spot = spot_override if spot_override is not None else ((trial_idx % spots) + 1)
            round_num = (trial_idx // spots) + 1
            header = f"[第 {next_trial}/{total_episodes} 轮" if total_episodes > 0 else f"[第 {next_trial} 轮"
            if spots > 1:
                header += f" | 点位 {spot}/{spots} | 第 {round_num} 圈"
            header += "]"

            # 1) 回合前准备提示
            flush_console_keys()
            try:
                cmd = input(
                    f"\n{header} 摆好物体后按 [回车] 开跑（r=回起点 | t <任务>=改指令 | n <点位>=跳点位 | s=跳过 | q=结束）："
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n收到结束指令。")
                break

            if cmd.lower() in ("q", "quit", "exit"):
                break
            if cmd.lower() == "r":
                reset_home()
                continue
            if cmd.lower() == "s":
                spot_override = None
                trial_idx += 1
                print("  已跳过本轮。")
                continue
            if cmd.lower().startswith("t "):
                new_task = cmd[2:].strip()
                if new_task:
                    current_task = new_task
                    controller.set_task(current_task)
                    print(f"  已切换任务指令：{current_task!r}")
                continue
            if cmd.lower().startswith("n "):
                try:
                    spot_override = max(1, int(cmd[2:].strip()))
                    print(f"  下一轮将标记为点位 {spot_override}")
                except ValueError:
                    print("  点位必须是正整数，例如 n 5")
                continue

            # 2) 可选抓拍起始帧
            snap_dir = Path(args.snapshot_dir) / session_id
            if args.save_snapshots:
                try:
                    save_snapshot(ctx.hardware.robot_wrapper, snap_dir / f"t{next_trial:03d}_s{spot:02d}_start.jpg", cam_names)
                except Exception as exc:
                    print(f"  （起始抓拍失败：{exc}）")

            # 3) 启动本轮策略推理（热启动，免重载！）
            state.segment_started.clear()
            state.segment_ended.clear()
            state.last_cadence = ""
            detector.reset()
            if current_task != controller.task:
                controller.set_task(current_task)

            ep_before = dataset.num_episodes if dataset is not None else 0
            if not controller.start():
                print("❌ 无法启动本轮（控制器已停止或失败）。")
                break
            state.segment_started.wait(timeout=5.0)

            result = run_segment_poll(
                controller, state, tap, detector,
                duration=float(args.duration), stop_on_grasp=bool(args.stop_on_grasp),
            )
            duration_s = result.duration_s
            early_stop = result.early_stop
            emergency = result.emergency
            gripper_end = result.gripper_end
            episode_index: int | None = None
            if dataset is not None and dataset.num_episodes > ep_before:
                episode_index = dataset.num_episodes - 1

            if labels_path is not None:
                pending_label = {
                    "session_id": session_id,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "model_name": meta["model_name"],
                    "policy_type": meta["policy_type"],
                    "checkpoint": meta["checkpoint"],
                    "inference_mode": meta["inference_mode"],
                    "overrides": meta["overrides"],
                    "task": current_task,
                    "trial": next_trial,
                    "spot": spot,
                    "round": round_num,
                    "duration_s": round(duration_s, 2),
                    "early_stop": early_stop,
                    "auto_grasp": int(result.grasped),
                    "gripper_end": None if gripper_end is None else round(gripper_end, 1),
                    "episode_index": episode_index,
                    "record_repo": record_repo,
                    "notes": args.notes,
                }

            if state.failed.is_set():
                print("\n❌ 运行过程中发生异常：\n" + (controller.failure_traceback or ""))
                flush_pending("engine_failed")
                break

            # 4) 可选结束帧抓拍
            if args.save_snapshots:
                try:
                    save_snapshot(ctx.hardware.robot_wrapper, snap_dir / f"t{next_trial:03d}_s{spot:02d}_end.jpg", cam_names)
                except Exception as exc:
                    print(f"  （结束抓拍失败：{exc}）")

            # 5) 急停分支 vs 正常结束回起点
            if emergency:
                flush_console_keys()
                try:
                    choice = input("  急停处理：[r] 确认安全后回起点并继续打分 | [p] 收臂退出 | [x] 立刻断力矩退出：").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    choice = "x"
                if choice == "x":
                    cut_torque_now = True
                    should_park = False
                    flush_pending("estop_cut_torque")
                    break
                if choice == "p":
                    should_park = True
                    flush_pending("estop_park")
                    break
                reset_home()
            else:
                print(f"  本轮结束（{duration_s:.1f}s，{early_stop}"
                      + (f"，夹爪 {gripper_end:.1f}" if gripper_end is not None else "")
                      + ("，自动判定：已夹持" if result.grasped else "")
                      + "），正在回起点…")
                reset_home()

            if state.last_cadence:
                print(f"  节拍：{state.last_cadence}")

            # 6) 本轮快速打分（--auto-grade 时回车直接采纳自动判定）
            suggested = "2" if result.grasped else "3"
            auto_hint = f" | 回车=自动判{'仅抓起' if result.grasped else '失败'}" if args.auto_grade else ""
            flush_console_keys()
            while True:
                try:
                    grade_raw = input(
                        f"  打分 [1/y=成功 | 2/g=仅抓起 | 3/n=失败 | d=作废重测 | q=结束]{auto_hint} (空格后可附原因)："
                    )
                except (EOFError, KeyboardInterrupt):
                    grade_raw = "q"
                if args.auto_grade and not grade_raw.strip():
                    grade_raw = suggested
                action, grasped, success, reason = parse_grade_input(grade_raw)
                if action != "invalid":
                    break
                print("  请输入 1(成功) / 2(仅抓起) / 3(失败) / d(重测) / q(结束)")

            if action == "quit":
                flush_pending("quit")
                break
            if action == "discard":
                flush_pending("discard")
                print("  已作废本轮，点位与轮次不变。")
                continue

            rec = TrialRecord(
                timestamp=datetime.now().isoformat(timespec="seconds"),
                session_id=session_id,
                model_name=meta["model_name"],
                policy_type=meta["policy_type"],
                checkpoint=meta["checkpoint"],
                inference_mode=meta["inference_mode"],
                overrides=meta["overrides"],
                task=current_task,
                trial=next_trial,
                spot=spot,
                round_num=round_num,
                duration_s=duration_s,
                grasped=grasped,
                success=success,
                early_stop=early_stop,
                gripper_end=gripper_end,
                cadence=state.last_cadence,
                reason=reason,
                notes=args.notes,
                auto_grasp=int(result.grasped),
                episode_index=episode_index,
                record_repo=record_repo,
            )
            append_csv(csv_path, rec)
            flush_pending("save", grasped, success, reason)
            records.append(rec)
            trial_idx += 1
            spot_override = None
            print(f"  ✓ 已记录 | {format_running_stats(records)}")

    finally:
        flush_pending("interrupted")
        print("\n正在结束评测会话…")
        controller.stop()
        serve_thread.join(timeout=5.0)
        tap.detach()
        robot = ctx.hardware.robot_wrapper.inner
        try:
            if robot.is_connected:
                if cut_torque_now:
                    print("急停断力矩：立即释放力矩并断开连接！")
                    robot.config.disable_torque_on_disconnect = True
                    ctx.runtime.cfg.return_to_initial_position = False
                elif should_park:
                    ok = smooth_move_joints(ctx.hardware.robot_wrapper, td.PARK, HOME_SPEED, label="收臂到折叠休息位")
                    if not ok:
                        print("收臂被中断，立即释放力矩。")
                    robot.config.disable_torque_on_disconnect = True
                    ctx.runtime.cfg.return_to_initial_position = False
                else:
                    print("已启用 --no-park：回到起点并保持力矩。")
                    robot.config.disable_torque_on_disconnect = False
                    ctx.runtime.cfg.return_to_initial_position = True
        finally:
            strategy.teardown(ctx)
            if should_park or cut_torque_now:
                print("已收臂并关闭力矩。")
            else:
                print("已停在起点（力矩保持）。")

    print_session_summary(records, csv_path)
    if record_info is not None:
        print(f"全量数据：{record_info['root']}")
        print(f"轮次标签：{record_info['labels_path']}（disposition=save 的轮次可按 grasped/success/reason 筛选）")
    return 0


# ---------------------------------------------------------------------------
# 7. CLI 入口
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="通用 LeRobot 真机免重启连续评测脚本（ACT / Diffusion / SmolVLA / 任意策略通用）"
    )
    ap.add_argument(
        "policy",
        nargs="?",
        default=None,
        help="本地模型路径（pretrained_model、父目录或 checkpoints/<step>）或 Hub repo_id；远程模式可省略",
    )
    ap.add_argument("--task", default=None, help="语言指令（默认尝试从训练数据集自动读取）")
    ap.add_argument("--episodes", type=int, default=20, help="评测总轮数，0 = 不限轮数（默认 20）")
    ap.add_argument("--spots", type=int, default=10, help="桌面固定点位数，用于自动提示 点位 1..K 循环（默认 10）")
    ap.add_argument("--duration", type=float, default=20.0, help="单轮最长运行秒数（默认 20，可随时空格提前结束）")
    ap.add_argument("--fps", type=int, default=30, help="控制频率 Hz（默认 30）")
    ap.add_argument("--max-step", type=float, default=10.0, help="每帧单关节最大变化（度），防策略突跳（默认 10；0=不限）")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="推理设备（默认 auto）")

    # 通用策略/推理覆写（兼容 ACT / Diffusion / SmolVLA / GR00T / 远程推理）
    ap.add_argument(
        "-o",
        "--policy-override",
        action="append",
        default=[],
        help="运行时覆写策略配置 key=val，可重复（如 -o n_action_steps=50 或 -o num_inference_steps=10）",
    )
    ap.add_argument(
        "--rename-map",
        action="append",
        default=[],
        help="相机键映射，可重复：简写 wrist=camera2 或完整 JSON（默认先继承 train_config.json）",
    )
    ap.add_argument(
        "--inference",
        default="auto",
        choices=["auto", "sync", "rtc", "remote"],
        help="推理后端（默认 auto：相对动作/GR00T 自动选 rtc，其余选 sync）",
    )
    ap.add_argument("--rtc-horizon", type=int, default=None, help="RTC execution_horizon（默认取模型 n_action_steps）")
    ap.add_argument("--rtc-queue-threshold", type=int, default=0, help="RTC queue_threshold（默认 0）")
    ap.add_argument("--remote-endpoint", default="tcp/127.0.0.1:7447", help="远程 lerobot-policy-server 地址")
    ap.add_argument("--remote-deployment", default="", help="远程部署名（--inference remote 必填）")
    ap.add_argument("--remote-semantics", default="so101-position-v1", help="远程语义名（--inference remote 必填）")
    ap.add_argument("--remote-mode", default="chunk", help="远程执行模式（默认 chunk）")
    ap.add_argument("--remote-encoding", default="jpeg", choices=["raw", "jpeg"], help="远程图像编码（默认 jpeg）")
    ap.add_argument("--cameras", default="", help="远程模式显式指定物理相机名，逗号分隔（如 wrist,top）")
    ap.add_argument("--cam", action="append", default=[], help="手动指定相机索引 name=idx，可重复（如 --cam wrist=0）")
    ap.add_argument("--cam-size", default="", help="强制相机采集分辨率 WxH（如 640x480）；默认自动匹配")

    # 硬件与起点/收臂选项
    ap.add_argument("--port", default="", help="手动指定从臂串口（默认用 tools/wiring.py 自动识别）")
    ap.add_argument("--robot-id", default="so101_follower", help="从臂标定文件名（不含 .json）")
    ap.add_argument("--home-pose", default=str(HOME_POSE_DEFAULT), help="初始悬停位形 JSON 路径")
    ap.add_argument("--no-home", action="store_true", help="启动时不自动回 home_pose，以当前姿态为起点")
    ap.add_argument("--no-park", action="store_true", help="结束时停在起点并保持力矩，不收到折叠休息位")

    # 记录与诊断
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="评测结果 CSV 路径")
    ap.add_argument("--name", default="", help="自定义写入 CSV 的模型名")
    ap.add_argument("--checkpoint", default="", help="自定义写入 CSV 的 checkpoint 标签")
    ap.add_argument("--notes", default="", help="附加到本批每条记录的备注（如场景/灯光说明）")
    ap.add_argument("--save-snapshots", action="store_true", help="每轮保存起始/结束腕部（及俯视）抓拍图")
    ap.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT_DIR), help="抓拍图保存目录")
    ap.add_argument("--record", action="store_true", help="全量记录：每帧关节/动作/双相机视频写入 LeRobotDataset（每轮一个 episode）")
    ap.add_argument("--record-dir", default=str(DEFAULT_RECORD_DIR), help="全量记录数据集的存放根目录")
    ap.add_argument("--record-name", default="", help="自定义记录数据集名后缀（默认用模型名）")
    ap.add_argument("--auto-grade", action="store_true", help="打分时回车直接采纳自动判定（夹持=仅抓起，否则=失败）")
    ap.add_argument("--stop-on-grasp", action="store_true", help="自动判定稳定夹持后立即结束本轮")
    ap.add_argument("--grasp-open-min", type=float, default=33.0, help="判定前夹爪须先张开到该值以上（0-100 量程，默认 33；真机校准：策略接近时张开峰值约 37-45，起点约 23）")
    ap.add_argument("--grasp-hold-band", default="15,70", help="夹持带 下限,上限：收拢到带内视为夹住物体（默认 15,70；真机校准：夹空/压顶全闭约 14，夹住方块约 17-21）")
    ap.add_argument("--grasp-hold-s", type=float, default=1.0, help="带内稳定保持多少秒判为抓起（默认 1.0）")
    ap.add_argument("--grasp-stable-tol", type=float, default=2.0, help="稳定窗口内夹爪最大波动（默认 2.0）")
    ap.add_argument("--online", action="store_true", help="允许联网访问 HuggingFace Hub（默认离线防卡顿）")
    ap.add_argument("--check", action="store_true", help="只检查模型解析、配置覆写与相机规划，不连接机械臂")
    return ap.parse_args(argv)


@dataclass
class ModelInfo:
    """模型解析结果（不触碰硬件），供评测主循环与 grasp_skill 复用。"""

    policy_dir: Path | None
    cfg_json: dict[str, Any]
    train_cfg: dict[str, Any]
    policy_cfg: Any | None
    resolved_device: str | None
    policy_type: str
    eff_inf_mode: str
    rename_map: dict[str, str]
    task: str
    model_name: str
    ckpt_label: str
    cli_overrides: list[str]
    meta: dict[str, str]


class EvalSetupError(RuntimeError):
    """硬件/相机/起点文件等装配失败，消息可直接展示给用户。"""


def resolve_model_args(args: argparse.Namespace) -> ModelInfo:
    """解析模型目录、训练元数据、策略配置与相机映射（不触碰硬件，出错立即失败）。"""
    policy_dir: Path | None = None
    cfg_json: dict[str, Any] = {}
    train_cfg: dict[str, Any] = {}
    if args.policy:
        policy_dir = resolve_policy_dir(args.policy)
        if policy_dir is not None:
            cfg_json = read_json_if_exists(policy_dir / "config.json")
            train_cfg = read_json_if_exists(policy_dir / "train_config.json")
            print(f"模型目录：{policy_dir}")
        else:
            print(f"模型来源（Hub）：{args.policy}")

    base_rename = train_cfg.get("rename_map") if isinstance(train_cfg.get("rename_map"), dict) else {}
    rename_map = parse_rename_map(args.rename_map, base_map=base_rename)
    task = args.task if args.task is not None else infer_default_task(train_cfg)
    auto_name, auto_ckpt = infer_model_identity(args.policy or args.remote_deployment, policy_dir, train_cfg)
    model_name = args.name or auto_name
    ckpt_label = args.checkpoint or auto_ckpt
    cli_overrides, auto_notes = build_policy_cli_overrides(args.policy_override, cfg_json, args.online)

    for note in auto_notes:
        print(f"  [自动配置] {note}")

    policy_cfg = None
    resolved_device: str | None = None
    if args.inference != "remote":
        import lerobot.policies  # noqa: F401  注册全部内置策略配置类
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.utils import register_third_party_plugins

        register_third_party_plugins()
        resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        src = str(policy_dir) if policy_dir is not None else args.policy
        policy_cfg = PreTrainedConfig.from_pretrained(src, cli_overrides=cli_overrides)
        policy_cfg.pretrained_path = src
        policy_cfg.device = resolved_device

    policy_type = getattr(policy_cfg, "type", "remote") if policy_cfg is not None else "remote"
    eff_inf_mode = args.inference
    if eff_inf_mode == "auto":
        needs_rtc = policy_cfg is not None and (
            bool(getattr(policy_cfg, "use_relative_actions", False)) or policy_type == "groot"
        )
        eff_inf_mode = "rtc" if needs_rtc else "sync"

    print(
        f"策略类型：{policy_type} | 设备：{resolved_device or 'remote'} | 推理模式：{eff_inf_mode}"
        + (f" | rename_map：{rename_map}" if rename_map else "")
    )
    if cli_overrides:
        print(f"配置覆写：{' '.join(cli_overrides)}")

    meta = {
        "model_name": model_name,
        "policy_type": policy_type,
        "checkpoint": ckpt_label,
        "inference_mode": eff_inf_mode,
        "overrides": ";".join(cli_overrides),
        "task": task,
    }
    return ModelInfo(
        policy_dir, cfg_json, train_cfg, policy_cfg, resolved_device, policy_type, eff_inf_mode,
        rename_map, task, model_name, ckpt_label, cli_overrides, meta,
    )


def build_eval_stack(args: argparse.Namespace, mi: ModelInfo) -> dict[str, Any]:
    """识别硬件 → 规划相机 → 预对齐 → 一次性构建 RolloutContext（加载权重 + 连接硬件 + 打开相机）。

    返回 {ctx, strategy, plans, home_pose, session_id, record_info}；失败抛 EvalSetupError。
    """
    wcfg = wiring.load_config()
    prof_path = wiring.LEROBOT_HOME / "robots" / f"{wcfg['lelab_profile']}.json"
    profile = read_json_if_exists(prof_path)

    manual_cams = {k: int(v) for k, v in parse_kv_pairs(args.cam).items()}
    cam_size_override = None
    if args.cam_size:
        w_s, h_s = args.cam_size.lower().split("x", 1)
        cam_size_override = (int(w_s), int(h_s))
    explicit_cams = [c.strip() for c in args.cameras.split(",") if c.strip()]

    if args.port:
        port = args.port
        print(f"使用指定从臂串口：{port}")
    else:
        arms, arm_lines = wiring.detect_arms(profile, wcfg)
        print("机械臂识别：\n" + "\n".join(arm_lines))
        if "follower" not in arms:
            raise EvalSetupError("未识别出从臂，请先关掉 LeLab / 控制台并检查电源与 USB 线。")
        port = arms["follower"]

    detected_cams, cam_lines = wiring.detect_cameras(wcfg, "MSMF")
    print("相机识别：\n" + "\n".join(cam_lines))
    plans = plan_cameras(
        mi.policy_cfg, mi.rename_map, detected_cams, profile, manual_cams, explicit_cams, args.fps, cam_size_override
    )
    for p in plans:
        resize_s = f" -> 缩放至 {p.target_hw[1]}x{p.target_hw[0]}" if p.target_hw else ""
        print(f"  绑定相机：{p.phys_name} (MSMF #{p.index}) -> {p.policy_key} ({p.capture_hw[1]}x{p.capture_hw[0]}@{p.fps}fps{resize_s})")

    home_pose: dict[str, float] | None = None
    if not args.no_home:
        hp_path = Path(args.home_pose)
        if not hp_path.is_file():
            raise EvalSetupError(f"找不到起点位形文件 {hp_path}，请先在 LeLab 保存回中位形，或加 --no-home。")
        home_pose = json.loads(hp_path.read_text(encoding="utf-8"))

    # 预对齐 Goal_Position，防上电猛甩
    preflight_align_follower(port, args.robot_id)

    # --record：官方 Sentry 录制管线，每轮一个 episode，流式编码不阻塞控制节拍
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_cfg = None
    record_info: dict[str, Any] | None = None
    if getattr(args, "record", False):
        from lerobot.configs.dataset import DatasetRecordConfig

        slug = re.sub(r"[^0-9A-Za-z_]+", "_", args.record_name or mi.model_name).strip("_") or "model"
        ds_name = f"rollout_eval_{slug}_{session_id}"
        ds_root = Path(args.record_dir) / ds_name
        dataset_cfg = DatasetRecordConfig(
            repo_id=f"local/{ds_name}",
            root=str(ds_root),
            fps=int(args.fps),
            single_task=mi.task,
            push_to_hub=False,
            streaming_encoding=True,
            no_stamp=True,
        )
        record_info = {
            "repo_id": f"local/{ds_name}",
            "root": str(ds_root),
            "labels_path": str(ds_root.with_name(ds_name + ".labels.jsonl")),
            "meta_path": str(ds_root.with_name(ds_name + ".meta.json")),
        }

    from lerobot.rollout import LinkedEvent, build_rollout_context, create_strategy

    rollout_cfg = build_rollout_config(
        args, port, plans, mi.policy_cfg, mi.rename_map, mi.task, mi.resolved_device, dataset_cfg
    )
    obs_proc = make_observation_processor(plans)

    print("\n正在加载模型并连接硬件（全会话只加载一次）…")
    t_load = time.perf_counter()
    global_shutdown = threading.Event()
    ctx = build_rollout_context(
        rollout_cfg,
        LinkedEvent(global_shutdown),
        robot_observation_processor=obs_proc,
    )
    strategy = create_strategy(rollout_cfg.strategy)
    print(f"就绪！加载与连接耗时 {time.perf_counter() - t_load:.1f}s。")

    if record_info is not None:
        Path(record_info["meta_path"]).write_text(
            json.dumps(
                {
                    "session_id": session_id,
                    "meta": mi.meta,
                    "home_pose": home_pose,
                    "grasp_detector": {
                        "open_min": args.grasp_open_min,
                        "hold_band": args.grasp_hold_band,
                        "hold_s": args.grasp_hold_s,
                        "stable_tol": args.grasp_stable_tol,
                    },
                    "cameras": [{"name": p.phys_name, "policy_key": p.policy_key,
                                 "capture_hw": p.capture_hw, "target_hw": p.target_hw} for p in plans],
                    "fps": args.fps,
                    "max_step": args.max_step,
                },
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
        print(f"全量记录已启用：{record_info['root']}")

    return {
        "ctx": ctx, "strategy": strategy, "plans": plans, "home_pose": home_pose,
        "session_id": session_id, "record_info": record_info,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)

    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(name)s: %(message)s")

    if args.inference != "remote" and not args.policy:
        print("错误：请提供模型路径（本地目录或 Hub repo_id），或使用 --inference remote。")
        return 2

    mi = resolve_model_args(args)

    if args.check:
        # 仅检查模式：不占串口，用模拟可用相机展示规划结果
        wcfg = wiring.load_config()
        prof_path = wiring.LEROBOT_HOME / "robots" / f"{wcfg['lelab_profile']}.json"
        profile = read_json_if_exists(prof_path)
        manual_cams = {k: int(v) for k, v in parse_kv_pairs(args.cam).items()}
        cam_size_override = None
        if args.cam_size:
            w_s, h_s = args.cam_size.lower().split("x", 1)
            cam_size_override = (int(w_s), int(h_s))
        explicit_cams = [c.strip() for c in args.cameras.split(",") if c.strip()]
        fake_cams = {k: i for i, k in enumerate(wcfg.get("cameras", {}))}
        fake_cams.update(manual_cams)
        plans = plan_cameras(mi.policy_cfg, mi.rename_map, fake_cams, profile, manual_cams, explicit_cams, args.fps, cam_size_override)
        print("\n[--check 干检查通过]")
        print(f"  模型名称：{mi.model_name} | checkpoint：{mi.ckpt_label}")
        print(f"  默认任务：{mi.task!r}")
        for p in plans:
            resize_s = f" -> 缩放至 {p.target_hw[1]}x{p.target_hw[0]}" if p.target_hw else ""
            print(f"  相机规划：{p.phys_name} -> {p.policy_key}（采集 {p.capture_hw[1]}x{p.capture_hw[0]}@{p.fps}fps{resize_s}）")
        hp = Path(args.home_pose)
        print(f"  起点文件：{hp}（{'存在' if hp.is_file() else '不存在'}）")
        return 0

    try:
        stack = build_eval_stack(args, mi)
    except EvalSetupError as exc:
        print(str(exc))
        return 1
    return run_eval_session(
        args, stack["ctx"], stack["strategy"], stack["home_pose"], stack["plans"], mi.meta,
        stack["session_id"], stack["record_info"],
    )


if __name__ == "__main__":
    sys.exit(main())
