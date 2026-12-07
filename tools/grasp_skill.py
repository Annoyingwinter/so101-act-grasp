"""抓取 Skill：把"抓取"封装成可被上层（任务规划器 / π0.5 式高层模型）调用的低层技能。

固定接口：
  输入：模型目录 + 任务词 + 超时（+ 可选点位标签）
  输出：结构化结果 dict（CLI 下为 JSON），关键字段：
    grasped      —— 夹爪"先张开→收拢到夹持带→稳定保持"启发式判定是否夹住物体
    success      —— 当前成功判据 = 稳定夹持（后续可扩展"放到目标位置"检测）
    early_stop   —— auto_grasp（判定抓起自动结束）/ timeout（超时）/ estop（Ctrl+C 急停）
    duration_s / gripper_end / episode_index / record_repo

上层 import 用法（模型常驻内存，连续调用回合间零等待）：
    from grasp_skill import GraspSkill
    skill = GraspSkill(r"E:\\arm\\weights\\act_v1_grasp_cube", record=True)
    r1 = skill.attempt(timeout_s=15)                 # 用训练集默认任务词
    r2 = skill.attempt(task="pick up the red cube")  # SmolVLA 可换指令测泛化
    if r2["grasped"]:
        ...  # 上层接下一个子任务（移动 / 放置）
    skill.close()                                    # 25°/s 收臂 + 断力矩

CLI（每次尝试输出一行 JSON，结束输出汇总；退出码 0=至少一次抓起，1=全失败，2=装配错误）：
    python E:\\arm\\tools\\grasp_skill.py E:\\arm\\weights\\act_v1_grasp_cube --timeout 15
    python E:\\arm\\tools\\grasp_skill.py E:\\arm\\weights\\smolvla_v1 --task "pick up the cube" ^
        --attempts 5 --record --json-out E:\\arm\\outputs\\eval\\skill_run.json

安全闭环与 eval_loop 完全一致：上电预对齐 → 25°/s 回悬停起点 → 每帧单关节限幅 →
每次尝试后自动回起点 → Ctrl+C 先原地冻结保力矩（attempt 返回 early_stop="estop"，不盲目回位），
close() 时 25°/s 收到折叠休息位再断力矩。运行前必须关掉 LeLab / arm_console / teleop.bat，人站在臂旁。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 与 eval_loop 一致：在导入 cv2 / lerobot 前注入 MSMF OpenCV 与环境变量
MSMF_OPENCV = r"C:\Users\Public\opencv_msmf"
if os.path.isdir(MSMF_OPENCV) and MSMF_OPENCV not in sys.path:
    sys.path.insert(0, MSMF_OPENCV)
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
os.environ.setdefault("LELAB_WINDOWS_CAMERA_BACKEND", "MSMF")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import threading  # noqa: E402
from datetime import datetime  # noqa: E402
from typing import Any  # noqa: E402

import eval_loop as el  # noqa: E402
import teleop_demo as td  # noqa: E402


class GraspSkill:
    """常驻式抓取技能：构造时加载模型 + 连接硬件 + 回起点，attempt() 可反复调用。"""

    def __init__(
        self,
        model: str = "",
        task: str | None = None,
        *,
        record: bool = False,
        timeout_s: float = 15.0,
        fps: int = 30,
        max_step: float = 10.0,
        device: str = "auto",
        inference: str = "auto",
        overrides: list[str] | None = None,
        rename_map: list[str] | None = None,
        port: str = "",
        robot_id: str = "so101_follower",
        home_pose: str | None = None,
        no_home: bool = False,
        stop_on_grasp: bool = True,
        online: bool = False,
        record_dir: str | None = None,
        record_name: str = "",
        grasp_open_min: float = 45.0,
        grasp_hold_band: str = "8,70",
        grasp_hold_s: float = 1.0,
        grasp_stable_tol: float = 2.0,
        remote_endpoint: str = "",
        remote_deployment: str = "",
        remote_semantics: str = "so101-position-v1",
        cameras: str = "",
        notes: str = "",
    ):
        argv: list[str] = []
        if model:
            argv.append(model)
        if task is not None:
            argv += ["--task", task]
        argv += [
            "--duration", str(timeout_s), "--fps", str(fps), "--max-step", str(max_step),
            "--device", device, "--inference", inference, "--robot-id", robot_id,
            "--grasp-open-min", str(grasp_open_min), "--grasp-hold-band", grasp_hold_band,
            "--grasp-hold-s", str(grasp_hold_s), "--grasp-stable-tol", str(grasp_stable_tol),
        ]
        if record:
            argv.append("--record")
        if record_dir:
            argv += ["--record-dir", record_dir]
        if record_name:
            argv += ["--record-name", record_name]
        if stop_on_grasp:
            argv.append("--stop-on-grasp")
        if online:
            argv.append("--online")
        if no_home:
            argv.append("--no-home")
        if home_pose:
            argv += ["--home-pose", home_pose]
        if port:
            argv += ["--port", port]
        if notes:
            argv += ["--notes", notes]
        if cameras:
            argv += ["--cameras", cameras]
        if remote_endpoint:
            argv += ["--remote-endpoint", remote_endpoint]
        if remote_deployment:
            argv += ["--remote-deployment", remote_deployment]
        if remote_semantics:
            argv += ["--remote-semantics", remote_semantics]
        for item in overrides or []:
            argv += ["-o", item]
        for item in rename_map or []:
            argv += ["--rename-map", item]

        self.args = el.parse_args(argv)
        if not self.args.online:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(name)s: %(message)s")

        self._mi = el.resolve_model_args(self.args)
        self._stack = el.build_eval_stack(self.args, self._mi)
        self._ctx = self._stack["ctx"]
        self._strategy = self._stack["strategy"]
        self._record_info = self._stack["record_info"]
        self._dataset = self._ctx.data.dataset if self._record_info is not None else None
        self._labels_path = Path(self._record_info["labels_path"]) if self._record_info is not None else None

        # 事件接线（与 eval_loop.run_eval_session 相同）
        from lerobot.rollout import RolloutController, RolloutEvent

        self.state = el.ControllerState()

        def on_event(event: RolloutEvent, payload: Any = None) -> None:
            if event is RolloutEvent.SEGMENT_STARTED:
                self.state.segment_ended.clear()
                self.state.segment_started.set()
            elif event is RolloutEvent.SEGMENT_ENDED:
                self.state.segment_ended.set()
            elif event is RolloutEvent.RESET_DONE:
                self.state.reset_ok = True
                self.state.reset_done.set()
            elif event in (RolloutEvent.RESET_FAILED, RolloutEvent.RESET_SKIPPED):
                self.state.reset_ok = False
                self.state.reset_done.set()
            elif event in (RolloutEvent.ENGINE_FAILED, RolloutEvent.STRATEGY_FAILED):
                self.state.failed.set()
                self.state.segment_ended.set()
                self.state.reset_done.set()
            elif event is RolloutEvent.STOPPED:
                self.state.stopped.set()
                self.state.segment_ended.set()
                self.state.reset_done.set()

        self._ctx.runtime.cadence_report = lambda msg: None

        home = self._stack["home_pose"]
        if home is not None:
            ok = el.smooth_move_joints(self._ctx.hardware.robot_wrapper, home, el.HOME_SPEED, label="回悬停起点")
            if not ok:
                raise RuntimeError("回起点被中断，Skill 初始化取消。")
            self._ctx.hardware.initial_position = {f"{j}.pos": float(home[j]) for j in td.JOINTS}

        self._strategy.setup(self._ctx)
        self.controller = RolloutController(self._strategy, self._ctx, on_event=on_event)
        self._serve = threading.Thread(target=self.controller.serve, name="grasp-skill-serve", daemon=True)
        self._serve.start()

        self.tap = el.ObservationTap(self._ctx.hardware.robot_wrapper)
        lo, hi = (float(x) for x in str(self.args.grasp_hold_band).split(","))
        self.detector = el.GraspDetector(
            self.args.grasp_open_min, lo, hi, self.args.grasp_hold_s, self.args.grasp_stable_tol
        )
        self._attempt_idx = 0
        self._closed = False

    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._mi.model_name

    @property
    def task(self) -> str:
        return self._mi.task

    def attempt(self, task: str | None = None, timeout_s: float | None = None, spot: int | None = None) -> dict[str, Any]:
        """执行一次抓取尝试：回起点 → 推理 → 判定抓起即停 / 超时 → 返回结构化结果。

        Ctrl+C 不会抛出：原地冻结保力矩，返回 early_stop="estop"，由上层决定后续（close() 收臂）。
        """
        if self._closed:
            raise RuntimeError("Skill 已关闭，不能再 attempt()。")
        if self.state.failed.is_set():
            raise RuntimeError("推理引擎或硬件异常：" + (self.controller.failure_traceback or ""))
        self._attempt_idx += 1
        cur_task = task if task is not None else self._mi.task
        timeout = float(timeout_s if timeout_s is not None else self.args.duration)

        el.wait_reset_home(self.controller, self.state, cur_task)
        self.detector.reset()
        self.state.segment_started.clear()
        self.state.segment_ended.clear()
        if cur_task != self.controller.task:
            self.controller.set_task(cur_task)
        self._ctx.runtime.cfg.duration = timeout  # 本轮超时覆写

        ep_before = self._dataset.num_episodes if self._dataset is not None else 0
        if not self.controller.start():
            raise RuntimeError("无法启动本轮（控制器已停止或失败）。")
        self.state.segment_started.wait(timeout=5.0)

        result = el.run_segment_poll(
            self.controller, self.state, self.tap, self.detector,
            duration=timeout, stop_on_grasp=bool(self.args.stop_on_grasp), show_progress=False,
        )
        episode_index: int | None = None
        if self._dataset is not None and self._dataset.num_episodes > ep_before:
            episode_index = self._dataset.num_episodes - 1

        out: dict[str, Any] = {
            "skill": "grasp",
            "attempt": self._attempt_idx,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "session_id": self._stack["session_id"],
            "model_name": self._mi.model_name,
            "policy_type": self._mi.policy_type,
            "checkpoint": self._mi.ckpt_label,
            "task": cur_task,
            "spot": spot,
            "grasped": bool(result.grasped),
            "success": bool(result.grasped),  # 当前成功判据 = 稳定夹持
            "duration_s": round(result.duration_s, 2),
            "early_stop": result.early_stop,
            "gripper_end": None if result.gripper_end is None else round(result.gripper_end, 1),
            "episode_index": episode_index,
            "record_repo": self._record_info["repo_id"] if self._record_info is not None else "",
        }
        if self._labels_path is not None:
            el.append_jsonl(self._labels_path, {
                **out,
                "disposition": "auto",
                "discarded": False,
                "reason": "" if result.grasped else "未检测到稳定夹持",
                "notes": self.args.notes,
            })
        return out

    def close(self, park: bool = True) -> None:
        """结束会话：默认 25°/s 收臂到折叠休息位再断力矩；park=False 则回起点保持力矩。"""
        if self._closed:
            return
        self._closed = True
        self.controller.stop()
        self._serve.join(timeout=5.0)
        self.tap.detach()
        robot = self._ctx.hardware.robot_wrapper.inner
        try:
            if robot.is_connected:
                if park:
                    ok = el.smooth_move_joints(self._ctx.hardware.robot_wrapper, td.PARK, el.HOME_SPEED, label="收臂到折叠休息位")
                    if not ok:
                        print("收臂被中断，立即释放力矩。")
                    robot.config.disable_torque_on_disconnect = True
                    self._ctx.runtime.cfg.return_to_initial_position = False
                else:
                    robot.config.disable_torque_on_disconnect = False
                    self._ctx.runtime.cfg.return_to_initial_position = True
        finally:
            self._strategy.teardown(self._ctx)
            print("已收臂并关闭力矩。" if park else "已停在起点（力矩保持）。")

    def __enter__(self) -> "GraspSkill":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="抓取 Skill：固定接口 + 自动判定 + 结构化 JSON 结果（可被上层调用）")
    ap.add_argument("model", nargs="?", default="", help="本地模型目录或 Hub repo_id；远程模式可省略")
    ap.add_argument("--task", default=None, help="语言指令（默认从训练数据集自动读取）")
    ap.add_argument("--attempts", type=int, default=1, help="连续尝试次数（模型常驻，回合间零等待）")
    ap.add_argument("--timeout", type=float, default=15.0, help="单次尝试最长秒数")
    ap.add_argument("--spot-start", type=int, default=1, help="点位标签起始值（逐次 +1，仅用于记录）")
    ap.add_argument("--record", action="store_true", help="全量记录（LeRobotDataset：逐帧关节/动作/双相机视频）")
    ap.add_argument("--record-dir", default=None)
    ap.add_argument("--record-name", default="")
    ap.add_argument("--json-out", default="", help="把全部尝试结果汇总写入该 JSON 文件")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--inference", default="auto", choices=["auto", "sync", "rtc", "remote"])
    ap.add_argument("-o", "--policy-override", action="append", default=[])
    ap.add_argument("--rename-map", action="append", default=[])
    ap.add_argument("--port", default="")
    ap.add_argument("--robot-id", default="so101_follower")
    ap.add_argument("--home-pose", default=None)
    ap.add_argument("--no-home", action="store_true")
    ap.add_argument("--no-park", action="store_true", help="结束时停在起点保持力矩，不收臂")
    ap.add_argument("--no-stop-on-grasp", action="store_true", help="判定抓起后不自动结束，跑满超时")
    ap.add_argument("--grasp-open-min", type=float, default=45.0)
    ap.add_argument("--grasp-hold-band", default="8,70")
    ap.add_argument("--grasp-hold-s", type=float, default=1.0)
    ap.add_argument("--grasp-stable-tol", type=float, default=2.0)
    ap.add_argument("--remote-endpoint", default="")
    ap.add_argument("--remote-deployment", default="")
    ap.add_argument("--remote-semantics", default="so101-position-v1")
    ap.add_argument("--cameras", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--online", action="store_true")
    args = ap.parse_args(argv)

    if args.inference != "remote" and not args.model:
        print(json.dumps({"skill": "grasp", "error": "请提供模型路径，或使用 --inference remote"}, ensure_ascii=False))
        return 2

    try:
        skill = GraspSkill(
            args.model, args.task,
            record=args.record, timeout_s=args.timeout, device=args.device, inference=args.inference,
            overrides=args.policy_override, rename_map=args.rename_map, port=args.port, robot_id=args.robot_id,
            home_pose=args.home_pose, no_home=args.no_home, stop_on_grasp=not args.no_stop_on_grasp,
            online=args.online, record_dir=args.record_dir, record_name=args.record_name,
            grasp_open_min=args.grasp_open_min, grasp_hold_band=args.grasp_hold_band,
            grasp_hold_s=args.grasp_hold_s, grasp_stable_tol=args.grasp_stable_tol,
            remote_endpoint=args.remote_endpoint, remote_deployment=args.remote_deployment,
            remote_semantics=args.remote_semantics, cameras=args.cameras, notes=args.notes,
        )
    except Exception as exc:
        print(json.dumps({"skill": "grasp", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 2

    results: list[dict[str, Any]] = []
    try:
        for k in range(max(1, args.attempts)):
            r = skill.attempt(timeout_s=args.timeout, spot=args.spot_start + k)
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
            if r["early_stop"] == "estop":
                print("  ⚠ 急停后不再继续尝试，请检查机械臂与现场。")
                break
    finally:
        skill.close(park=not args.no_park)

    n = len(results)
    g = sum(1 for r in results if r["grasped"])
    summary = {
        "skill": "grasp",
        "model_name": skill.model_name,
        "attempts": n,
        "grasped": g,
        "grasp_rate": round(g / n, 3) if n else 0.0,
        "record_repo": results[0]["record_repo"] if results else "",
        "results": results,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"汇总已写入：{out_path}")
    print(f"抓取 Skill 汇总：{g}/{n} 次检测到稳定夹持" + (f"（{100 * g / n:.0f}%）" if n else ""))
    return 0 if g > 0 else 1


if __name__ == "__main__":
    sys.exit(main())