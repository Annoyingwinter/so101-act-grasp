"""免硬件自检：真实加载 ACT 权重 + 模拟从臂/相机，验证评测与 Skill 全链路。

验证项：
  1. GraspDetector 判定逻辑（正常抓起 / 夹空 / 未张开 三组序列）；
  2. eval_loop --record --stop-on-grasp --auto-grade：2 轮免重启循环，
     第 1 轮模拟夹爪"张开→收拢→保持"脚本触发自动抓起即停，第 2 轮跑满超时；
     检查 LeRobotDataset（parquet+mp4）、results.csv 新列、labels.jsonl、抓拍图；
  3. GraspSkill API：attempt() 结构化结果、episode 递增、自动标签、close() 收臂。

    python E:\\arm\\tools\\selftest_eval.py

不占串口、不开真实相机，可随时跑。产物在 E:\\arm\\outputs\\eval\\selftest\\<时间戳>\\。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MSMF_OPENCV = r"C:\Users\Public\opencv_msmf"
if os.path.isdir(MSMF_OPENCV) and MSMF_OPENCV not in sys.path:
    sys.path.insert(0, MSMF_OPENCV)
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
os.environ.setdefault("LELAB_WINDOWS_CAMERA_BACKEND", "MSMF")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import builtins  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402

import eval_loop as el  # noqa: E402
import teleop_demo as td  # noqa: E402
import wiring  # noqa: E402

MODEL = str(el.REPO_ROOT / "weights" / "act_v1_grasp_cube")
OUT_ROOT = el.REPO_ROOT / "outputs" / "eval" / "selftest" / datetime.now().strftime("%Y%m%d_%H%M%S")
MOCK_INSTANCES: list["MockFollower"] = []
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# 模拟从臂：关节即时跟随（带每帧限幅），相机输出与夹爪位置联动的合成图
# ---------------------------------------------------------------------------


class MockFollower:
    name = "so101_follower"
    supports_position_hold = True
    supports_command_hold = False

    def __init__(self, config):
        from lerobot.robots.so_follower import SO101FollowerConfig

        self.config_class = SO101FollowerConfig
        self.config = config
        self.robot_type = self.name
        self.id = config.id
        self.calibration = {}
        self._connected = False
        self._state = {j: 0.0 for j in td.JOINTS}
        self._state["gripper"] = 23.0
        self._cams = {name: (cfg.height, cfg.width, 3) for name, cfg in (config.cameras or {}).items()}
        self.cameras = {name: object() for name in self._cams}
        self._obs_feats = {f"{j}.pos": float for j in td.JOINTS}
        self._obs_feats.update(self._cams)
        self._act_feats = {f"{j}.pos": float for j in td.JOINTS}
        self._frame_n = 0
        self._script_t0: float | None = None
        self._script_armed = False
        self._obs_pending = False
        self._obs_action_pairs = 0

    # -- Robot 接口 --
    @property
    def observation_features(self):
        return dict(self._obs_feats)

    @property
    def action_features(self):
        return dict(self._act_feats)

    @property
    def is_connected(self):
        return self._connected

    @property
    def is_calibrated(self):
        return True

    def connect(self, calibrate: bool = True):
        self._connected = True

    def calibrate(self):
        pass

    def configure(self):
        pass

    def disconnect(self, disable_torque: bool = True):
        self._connected = False

    def arm_script(self):
        """进入推理回合后（连续出现"观测→动作"对，区别于回起点的纯动作插值），
        夹爪按 张开→收拢→保持 脚本走（验证自动判定用）。"""
        self._script_armed = True
        self._script_t0 = None
        self._obs_action_pairs = 0

    def _script_gripper(self, now: float) -> float | None:
        if not self._script_armed:
            return None
        if self._script_t0 is None:
            if self._obs_action_pairs < 2:
                return None
            self._script_t0 = now
        t = now - self._script_t0
        if t > 4.0:
            self._script_armed = False
            return None
        if t < 0.6:
            return 23.0 + (80.0 - 23.0) * (t / 0.6)
        if t < 1.2:
            return 80.0 + (30.0 - 80.0) * ((t - 0.6) / 0.6)
        return 30.0

    def get_observation(self):
        self._frame_n += 1
        self._obs_pending = True
        obs = {f"{j}.pos": float(self._state[j]) for j in td.JOINTS}
        g = self._state["gripper"]
        for name, (h, w, _) in self._cams.items():
            frame = np.empty((h, w, 3), dtype=np.uint8)
            frame[:] = (40, 60, 90)
            x = int(max(0.0, min(100.0, g)) / 100.0 * (w - 80))
            frame[:, x : x + 80] = (200, 120, 60)
            frame[(self._frame_n * 3) % h, :] = (255, 255, 255)
            obs[name] = frame
        return obs

    def send_action(self, action):
        now = time.monotonic()
        limit = getattr(self.config, "max_relative_target", None)
        applied = {}
        for key in self._act_feats:
            j = key.removesuffix(".pos")
            target = float(action[key])
            cur = self._state[j]
            if limit:
                target = cur + max(-float(limit), min(float(limit), target - cur))
            self._state[j] = target
            applied[key] = target
        if self._obs_pending:
            self._obs_action_pairs += 1
            self._obs_pending = False
        else:
            self._obs_action_pairs = 0
        scripted = self._script_gripper(now)
        if scripted is not None:
            self._state["gripper"] = scripted
            applied["gripper.pos"] = scripted
        return applied


# ---------------------------------------------------------------------------
# 1. GraspDetector 单元测试
# ---------------------------------------------------------------------------


def test_detector() -> None:
    print("\n== 1. GraspDetector 判定逻辑（真机校准阈值 33 / [15,70]）==")
    det = el.GraspDetector(33.0, 15.0, 70.0, 1.0, 2.0)
    t = 0.0
    seq = [23.0] * 5 + [80.0] * 10 + [30.0] * 40  # 起点半闭 → 张开 → 收拢保持
    grasped_at = None
    for i, g in enumerate(seq):
        t = i / 30.0
        if det.feed(t, g):
            grasped_at = t
            break
    check("正常抓起序列判为夹持", grasped_at is not None and grasped_at >= 1.2, f"t={grasped_at}")

    # 真机漏检回归：策略接近时张开峰值仅 37-41（旧阈值 45 会漏），收拢到 17-21 夹住方块
    for peak, close in ((39.7, 16.8), (41.5, 20.6), (37.1, 21.2)):
        det.reset()
        seq = [23.0] * 5 + [peak] * 8 + [close] * 40
        ok = any(det.feed(i / 30.0, g) for i, g in enumerate(seq))
        check(f"低张开峰值 {peak} 夹住 {close} 判为夹持", ok)

    # 真机误判回归：夹空/压顶全闭约 14（< band_lo=15）应拒绝
    for peak, close in ((43.0, 14.8), (41.5, 14.1)):
        det.reset()
        seq = [23.0] * 5 + [peak] * 8 + [close] * 40
        ok = any(det.feed(i / 30.0, g) for i, g in enumerate(seq))
        check(f"全闭 {close}（夹空/压顶）不判夹持", not ok)

    det.reset()
    empty = [80.0] * 10 + [1.0] * 40  # 张开后全闭 = 夹空
    check("夹空（全闭）不判夹持", not any(det.feed(i / 30.0, g) for i, g in enumerate(empty)))

    det.reset()
    no_open = [30.0] * 60  # 从未张开（30 < 33），起点就半闭
    check("未张开不判夹持", not any(det.feed(i / 30.0, g) for i, g in enumerate(no_open)))


def test_stale_gate() -> None:
    """回归：回起点阶段的陈旧观测（上一轮释放值扫过张开带）不得触发开局误报。"""
    print("\n== 1b. 陈旧观测门控（t7 0.94s 误报回归）==")
    import types

    det = el.GraspDetector(33.0, 15.0, 70.0, 1.0, 2.0)
    base = time.monotonic()
    stale_t = base - 10.0  # 段起始之前的回位帧
    calls = {"n": 0}

    class FakeTap:
        def joints(self):
            calls["n"] += 1
            if calls["n"] == 1:
                return stale_t, {"gripper": 47.0}  # 陈旧：上一轮结束夹爪 47
            # 段内：起点半闭 23，合成时间戳推进 >1s（若无门控会累积成误报）
            return base + 0.1 + (calls["n"] - 1) * 0.2, {"gripper": 23.0}

    class FakeEvent:
        def __init__(self):
            self._n = 0

        def is_set(self):
            self._n += 1
            return self._n > 12

        def wait(self, timeout=None):
            time.sleep(0.005)

        def set(self):
            pass

    controller = types.SimpleNamespace(running=False, _segment_stop=FakeEvent())
    state = types.SimpleNamespace(segment_ended=FakeEvent())
    orig_key = el.poll_early_stop_key
    el.poll_early_stop_key = lambda: None
    try:
        res = el.run_segment_poll(controller, state, FakeTap(), det,
                                  duration=5.0, stop_on_grasp=True, show_progress=False)
    finally:
        el.poll_early_stop_key = orig_key
    check("陈旧回位观测不触发开局误报", not res.grasped and res.early_stop != "auto_grasp",
          f"grasped={res.grasped} stop={res.early_stop}")


# ---------------------------------------------------------------------------
# 2. eval_loop 全链路（--record --stop-on-grasp --auto-grade）
# ---------------------------------------------------------------------------


def install_mocks() -> None:
    import lerobot.rollout.context as rctx

    orig_factory = rctx.make_robot_from_config

    def fake_factory(cfg):
        from lerobot.robots.so_follower import SO101FollowerConfig

        if isinstance(cfg, SO101FollowerConfig):
            m = MockFollower(cfg)
            MOCK_INSTANCES.append(m)
            return m
        return orig_factory(cfg)

    rctx.make_robot_from_config = fake_factory
    wiring.detect_arms = lambda profile, cfg: ({"follower": "COM_MOCK"}, ["  COM_MOCK = 从臂（模拟）"])
    wiring.detect_cameras = lambda cfg, backend: ({"wrist": 0, "top": 1}, ["  模拟相机 wrist=0 top=1"])
    el.preflight_align_follower = lambda port, robot_id: None


def test_eval_loop() -> dict:
    print("\n== 2. eval_loop 免重启循环 + 全量记录 + 自动判定 ==")
    out = OUT_ROOT / "eval"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "results.csv"
    record_dir = out / "records"

    start_calls = {"n": 0}
    grade_calls = {"n": 0}

    def fake_input(prompt: str = "") -> str:
        if "摆好物体" in prompt:
            start_calls["n"] += 1
            if start_calls["n"] == 1 and MOCK_INSTANCES:
                MOCK_INSTANCES[-1].arm_script()  # 第 1 轮触发自动抓起
            return ""
        if "打分" in prompt:
            grade_calls["n"] += 1
            return "" if grade_calls["n"] == 1 else "3 模拟失败原因"  # 第 1 轮回车采纳自动判定
        return "q"

    orig_input = builtins.input
    builtins.input = fake_input
    try:
        rc = el.main([
            MODEL, "--episodes", "2", "--spots", "2", "--duration", "4",
            "--record", "--stop-on-grasp", "--auto-grade", "--save-snapshots",
            "--csv", str(csv_path), "--record-dir", str(record_dir),
            "--snapshot-dir", str(out / "snaps"), "--notes", "selftest",
        ])
    finally:
        builtins.input = orig_input
    check("eval_loop 正常退出", rc == 0, f"rc={rc}")

    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    check("CSV 写入 2 轮", len(rows) == 2, f"rows={len(rows)}")
    if len(rows) == 2:
        check("第 1 轮自动抓起即停", rows[0]["early_stop"] == "auto_grasp" and rows[0]["auto_grasp"] == "1",
              f"early_stop={rows[0]['early_stop']}")
        check("第 1 轮回车采纳自动打分（仅抓起）", rows[0]["grasped"] == "1" and rows[0]["success"] == "0")
        check("第 2 轮超时结束并记录失败原因", rows[1]["early_stop"] == "timeout" and rows[1]["reason"] == "模拟失败原因")
        check("episode_index 关联", rows[0]["episode_index"] == "0" and rows[1]["episode_index"] == "1",
              f"{rows[0]['episode_index']},{rows[1]['episode_index']}")

    ds_dirs = sorted(record_dir.glob("rollout_eval_*"))
    ds_dirs = [d for d in ds_dirs if d.is_dir()]
    check("生成记录数据集目录", len(ds_dirs) == 1)
    info = {"dataset_root": ds_dirs[0] if ds_dirs else None, "csv": csv_path}
    if ds_dirs:
        root = ds_dirs[0]
        labels = root.with_name(root.name + ".labels.jsonl")
        check("labels.jsonl 存在", labels.is_file())
        if labels.is_file():
            labs = [json.loads(x) for x in labels.read_text(encoding="utf-8").splitlines() if x.strip()]
            check("标签 2 条且 disposition=save", len(labs) == 2 and all(x["disposition"] == "save" for x in labs))
        check("会话元信息存在", root.with_name(root.name + ".meta.json").is_file())
        validate_dataset(root, expect_episodes=2)
    snaps = list((out / "snaps").rglob("*.jpg"))
    check("起始/结束抓拍图 4 张", len(snaps) == 4, f"n={len(snaps)}")
    return info


def validate_dataset(root: Path, expect_episodes: int) -> None:
    from lerobot.datasets import LeRobotDataset

    repo_id = "local/" + root.name
    ds = LeRobotDataset(repo_id, root=root)
    check(f"数据集 episode 数 = {expect_episodes}", ds.num_episodes == expect_episodes, f"n={ds.num_episodes}")
    feats = ds.features
    check("含 observation.state / action / 视频特征",
          "observation.state" in feats and "action" in feats
          and any(k.startswith("observation.images.") for k in feats))
    frame = ds[0]
    check("首帧可读且含关节与图像", "observation.state" in frame and "action" in frame
          and any(k.startswith("observation.images.") for k in frame))
    videos = list(root.rglob("*.mp4"))
    check("mp4 视频已编码落盘", len(videos) >= 1 and all(v.stat().st_size > 0 for v in videos),
          f"n={len(videos)}")
    pq = list(root.rglob("*.parquet"))
    check("parquet 关节/动作数据落盘", len(pq) >= 1, f"n={len(pq)}")
    ds.finalize()


# ---------------------------------------------------------------------------
# 3. GraspSkill API
# ---------------------------------------------------------------------------


def test_skill() -> None:
    print("\n== 3. GraspSkill 封装接口 ==")
    from grasp_skill import GraspSkill

    out = OUT_ROOT / "skill"
    out.mkdir(parents=True, exist_ok=True)
    skill = GraspSkill(MODEL, record=True, timeout_s=6.0, record_dir=str(out / "records"), notes="selftest-skill")
    try:
        check("构造后机械臂已连接", skill._ctx.hardware.robot_wrapper.is_connected)
        MOCK_INSTANCES[-1].arm_script()
        r1 = skill.attempt(timeout_s=6.0, spot=1)
        check("attempt1 自动判定抓起", r1["grasped"] is True and r1["early_stop"] == "auto_grasp",
              f"early_stop={r1['early_stop']}")
        check("attempt1 结构化字段齐全",
              all(k in r1 for k in ("skill", "success", "duration_s", "gripper_end", "episode_index", "record_repo")))
        r2 = skill.attempt(timeout_s=2.0, spot=2)
        check("attempt2 免重启连续执行", r2["attempt"] == 2 and r2["duration_s"] <= 3.0,
              f"duration={r2['duration_s']}")
        check("episode 递增关联", r1["episode_index"] == 0 and r2["episode_index"] == 1,
              f"{r1['episode_index']},{r2['episode_index']}")
    finally:
        skill.close()
    check("close() 后已断开", not skill._ctx.hardware.robot_wrapper.is_connected)

    ds_dirs = [d for d in (out / "records").glob("rollout_eval_*") if d.is_dir()]
    if ds_dirs:
        root = ds_dirs[0]
        labels = root.with_name(root.name + ".labels.jsonl")
        labs = [json.loads(x) for x in labels.read_text(encoding="utf-8").splitlines() if x.strip()] if labels.is_file() else []
        check("Skill 自动标签 disposition=auto", len(labs) == 2 and all(x["disposition"] == "auto" for x in labs))
        validate_dataset(root, expect_episodes=2)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(f"免硬件自检产物目录：{OUT_ROOT}")
    test_detector()
    test_stale_gate()
    install_mocks()
    test_eval_loop()
    test_skill()
    print("\n" + "=" * 60)
    if FAILURES:
        print(f"自检失败 {len(FAILURES)} 项：{FAILURES}")
        return 1
    print("全部自检通过 ✔（真实权重 + 模拟从臂，未触碰硬件）")
    return 0


if __name__ == "__main__":
    sys.exit(main())