"""在真臂上测试一个训练好的策略（lerobot-rollout），前后都保证手臂不乱动、不砸。

流程：
  1. 认接线：哪个串口是从臂、腕部相机在 MSMF 下是几号（tools/wiring.py）；
  2. 回初始位置：从臂以 25°/s 移到录制时的初始位置（LeLab 的 home_pose.json），保持力矩——
     策略是从这个位置开始学的，起点不对它就不会做；
  3. 跑策略：lerobot-rollout，CPU 推理，跑 --duration 秒或按 Ctrl+C 提前结束；
     结束时 rollout 自己把手臂插值回起点，且不断力矩（否则从起点高度直接掉下来）；
  4. 收臂：以 25°/s 收到折叠休息位，再断力矩。

    python E:\\arm\\tools\\eval_policy.py E:\\arm\\weights\\act_v1_grasp_cube\\pretrained_model
    python ... --duration 40 --task "pick up the gray cube and place it in the black ring"
    python ... --no-park     # 结束后停在起点、保持力矩（连续测好几次时用）

必须在 LeLab / arm_console / teleop.bat 都关掉时跑（串口和相机被占）。人要在臂旁边，随时准备按 Ctrl+C。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import teleop_demo as td  # noqa: E402  (step_towards / read_pos / park / retry / PARK)
import wiring  # noqa: E402

HOME_POSE = wiring.LEROBOT_HOME / "saved_configs" / "home_pose.json"
DEFAULT_TASK = "pick up the gray cube and place it in the black ring"
HOME_SPEED = 25.0
MSMF_OPENCV = r"C:\Users\Public\opencv_msmf"   # 能真正打开 MSMF 腕部相机的 OpenCV（见 start_lelab.bat）


def follower(port: str):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    f = SO101Follower(SO101FollowerConfig(port=port, id="so101_follower"))
    td.retry("从臂连接", f.bus.connect)
    td.retry("从臂设目标", lambda: f.bus.sync_write("Goal_Position", td.read_pos(f.bus)))
    td.retry("从臂配置并开力矩", f.configure)
    return f


def go_home(f, home: dict) -> None:
    cur = td.read_pos(f.bus)
    target = {j: home[j] for j in td.JOINTS}
    gap = max(abs(target[j] - cur[j]) for j in td.JOINTS)
    print(f"回初始位置（{HOME_SPEED:.0f}°/s，最大差 {gap:.0f}°，约 {gap / HOME_SPEED:.0f}s）…")
    while td.step_towards(cur, target, HOME_SPEED / td.FPS) > 0.5:
        f.bus.sync_write("Goal_Position", cur)
        time.sleep(1 / td.FPS)
    f.bus.sync_write("Goal_Position", target)
    time.sleep(0.8)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("policy_dir")
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--duration", type=float, default=30.0, help="秒；到时自动结束")
    ap.add_argument("--max-step", type=float, default=10.0, help="每帧关节最大变化（度），防止策略输出突跳")
    ap.add_argument("--no-park", action="store_true", help="结束后停在起点、保持力矩")
    args = ap.parse_args()

    pdir = Path(args.policy_dir).resolve()
    cfg = json.loads((pdir / "config.json").read_text(encoding="utf-8"))
    cams_needed = [k.removeprefix("observation.images.") for k, v in cfg["input_features"].items() if v["type"] == "VISUAL"]
    home = json.loads(HOME_POSE.read_text(encoding="utf-8"))

    wcfg = wiring.load_config()
    profile = json.loads((wiring.LEROBOT_HOME / "robots" / f"{wcfg['lelab_profile']}.json").read_text(encoding="utf-8"))
    arms, lines = wiring.detect_arms(profile, wcfg)
    print("接线识别：\n" + "\n".join(lines))
    if "follower" not in arms:
        print("没认出从臂（上面有原因），先检查电源和舵机线")
        return 1
    cams, lines = wiring.detect_cameras(wcfg, "MSMF")
    print("\n".join(lines))
    missing = [c for c in cams_needed if c not in cams]
    if missing:
        print(f"策略要的相机 {missing} 现在找不到（configs/wiring.json 里的设备名）")
        return 1
    cam_arg = "{" + ", ".join(
        f"{c}: {{type: opencv, index_or_path: {cams[c]}, width: {cfg['input_features'][f'observation.images.{c}']['shape'][2]}, "
        f"height: {cfg['input_features'][f'observation.images.{c}']['shape'][1]}, fps: 30, backend: 1400}}"
        for c in cams_needed) + "}"

    port = arms["follower"]
    f = follower(port)
    try:
        go_home(f, home)
    finally:
        f.bus.disconnect(disable_torque=False)   # 保持力矩交给 rollout，中间不掉
    print("已在初始位置。把方块和黑圈摆好（开始画面里要能看到），然后按回车开始；Ctrl+C 随时停止")
    try:
        input()
    except (KeyboardInterrupt, EOFError):
        print("取消")
        args.duration = 0

    if args.duration > 0:
        cmd = [
            str(Path(sys.executable).with_name("Scripts") / "lerobot-rollout.exe"),
            "--strategy.type=base",
            f"--policy.path={pdir}",
            "--policy.device=cpu",
            "--robot.type=so101_follower",
            f"--robot.port={port}",
            "--robot.id=so101_follower",
            f"--robot.cameras={cam_arg}",
            f"--robot.max_relative_target={args.max_step}",
            "--robot.disable_torque_on_disconnect=false",
            "--return_to_initial_position=true",
            f"--task={json.dumps(args.task)}",
            f"--duration={args.duration}",
        ]
        env = dict(os.environ, PYTHONPATH=MSMF_OPENCV, OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS="0", HF_HUB_OFFLINE="1")
        print("运行：" + " ".join(cmd[1:]) + "\n")
        try:
            subprocess.run(cmd, env=env, check=False)
        except KeyboardInterrupt:
            print("\n已停止策略（rollout 会把手臂插值回起点）")
            time.sleep(4)

    if args.no_park:
        print("停在起点，力矩保持。下次直接再运行本脚本即可")
        return 0
    f = follower(port)
    stop = {"hit": False}
    try:
        td.park(f, lambda: stop["hit"])
    except KeyboardInterrupt:
        stop["hit"] = True
    finally:
        f.bus.disconnect(disable_torque=True)
        print("已收臂，力矩已关")
    return 0


if __name__ == "__main__":
    sys.exit(main())
