"""演示用遥操作：主臂带从臂，比 lerobot-teleoperate 安全。

和原版的区别：
  * 自动认串口：读舵机里的标定偏移，认出哪个口是主臂、哪个是从臂（tools/wiring.py），换线不用改；
  * 不会猛甩：开力矩前先把从臂的目标设成它当前的位置；开跟随后从臂以 30°/s 慢慢追上主臂，
    所有关节差 < 4° 才切到正常跟随速度；
  * 开力矩偶发超时会自动重试（之前遇到过 elbow_flex 超时、wrist_roll 校验错）；
  * Ctrl+C 不会让手臂直接砸下去：先以 25°/s 把从臂收到折叠休息位，再断力矩。
    急用时再按一次 Ctrl+C 就立刻断力矩。

    python E:\\arm\\tools\\teleop_demo.py
    python E:\\arm\\tools\\teleop_demo.py --no-park     # Ctrl+C 直接断力矩（原版行为）

LeLab / arm_console 开着时串口被占，先关掉它们。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FPS = 30.0
HANDOVER_SPEED = 30.0   # °/s，开跟随时从臂追主臂的速度
HANDOVER_TOL = 4.0      # 所有关节差小于这个才算追上
FOLLOW_SPEED = 180.0    # °/s，追上之后的限速（每拍最多 6°）
PARK_SPEED = 25.0       # °/s，退出时收臂的速度
# 折叠休息位（录制数据里断电后的姿态，lift 靠机械限位）；pan / wrist_roll / gripper 保持当前值
PARK = {"shoulder_lift": -97.0, "elbow_flex": 92.0, "wrist_flex": 70.0}


def retry(what: str, fn, tries: int = 4):
    for i in range(tries):
        try:
            return fn()
        except (ConnectionError, RuntimeError, OSError) as e:
            if i == tries - 1:
                raise
            print(f"  {what} 失败（{e}），{0.3 * (i + 1):.1f}s 后重试")
            time.sleep(0.3 * (i + 1))


def step_towards(cur: dict, target: dict, max_step: float) -> float:
    """cur 每个关节最多往 target 走 max_step，原地修改；返回剩余最大差。"""
    gap = 0.0
    for j, goal in target.items():
        d = goal - cur[j]
        cur[j] += max(-max_step, min(max_step, d))
        gap = max(gap, abs(goal - cur[j]))
    return gap


def read_pos(bus) -> dict:
    return {j: float(v) for j, v in bus.sync_read("Present_Position").items() if j in JOINTS}


def connect(leader_port: str, follower_port: str):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    leader = SO101Leader(SO101LeaderConfig(port=leader_port, id="so101_leader"))
    follower = SO101Follower(SO101FollowerConfig(port=follower_port, id="so101_follower"))

    for name, dev in (("主臂", leader), ("从臂", follower)):
        retry(f"{name}连接", dev.bus.connect)
        if not dev.is_calibrated:   # 舵机里的标定和文件不一致：写回文件里的（要先断力矩）
            print(f"  {name}舵机里的标定和文件不一致，写回标定文件")
            retry(f"{name}断力矩", dev.bus.disable_torque)
            retry(f"{name}写标定", lambda d=dev: d.bus.write_calibration(d.calibration))
            time.sleep(0.2)          # 写 EEPROM 后舵机会忙一下

    retry("主臂配置", leader.configure)          # 主臂：位置模式、断力矩，人来掰
    # 从臂 configure() 结束时会开力矩，舵机会冲向寄存器里的旧目标；先把目标设成当前位置
    retry("从臂设目标", lambda: follower.bus.sync_write("Goal_Position", read_pos(follower.bus)))
    retry("从臂配置并开力矩", follower.configure)
    return leader, follower


def park(follower, interrupted) -> None:
    cur = read_pos(follower.bus)
    target = {**cur, **PARK}
    print(f"\n收臂到休息位（{PARK_SPEED:.0f}°/s）…再按 Ctrl+C 立刻断力矩")
    while not interrupted():
        gap = step_towards(cur, target, PARK_SPEED / FPS)
        follower.bus.sync_write("Goal_Position", cur)
        if gap < 0.5:
            time.sleep(0.8)
            break
        time.sleep(1 / FPS)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-park", action="store_true", help="Ctrl+C 直接断力矩，不收臂")
    args = ap.parse_args()

    import json

    import wiring

    cfg = wiring.load_config()
    profile = json.loads((wiring.LEROBOT_HOME / "robots" / f"{cfg['lelab_profile']}.json").read_text(encoding="utf-8"))
    arms, lines = wiring.detect_arms(profile, cfg)
    print("接线识别：\n" + "\n".join(lines))
    if "leader" not in arms or "follower" not in arms:
        print("两条臂没都认出来（看上面），先检查电源和舵机线")
        return 1
    print(f"主臂 {arms['leader']}  ->  从臂 {arms['follower']}")

    leader, follower = connect(arms["leader"], arms["follower"])
    cmd = read_pos(follower.bus)
    handover = True
    print("开始跟随：从臂先慢慢追上主臂。Ctrl+C 结束\n")
    n, t_report = 0, time.perf_counter()
    try:
        while True:
            t0 = time.perf_counter()
            try:
                goal = {k.removesuffix(".pos"): float(v) for k, v in leader.get_action().items()}
                speed = HANDOVER_SPEED if handover else FOLLOW_SPEED
                gap = step_towards(cmd, {j: goal[j] for j in JOINTS}, speed / FPS)
                follower.bus.sync_write("Goal_Position", cmd)
                errors = 0
            except (ConnectionError, RuntimeError, OSError) as e:   # 偶发串口读写错：跳过这一拍
                errors = locals().get("errors", 0) + 1
                if errors >= 30:
                    print(f"\n连续 {errors} 拍串口出错（{e}），停止跟随")
                    break
                time.sleep(1 / FPS)
                continue
            if handover and gap < HANDOVER_TOL:
                handover = False
                print("已追上主臂，正常跟随")
            n += 1
            if time.perf_counter() - t_report > 1.0:
                state = f"追主臂中，差 {gap:5.1f}°" if handover else "跟随中"
                print(f"\r{state}  {n / (time.perf_counter() - t_report):4.1f} Hz   ", end="", flush=True)
                n, t_report = 0, time.perf_counter()
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass

    stop = {"hit": False}
    try:
        if not args.no_park:
            park(follower, lambda: stop["hit"])
    except KeyboardInterrupt:
        stop["hit"] = True
    finally:
        for dev in (follower, leader):
            try:
                dev.bus.disconnect(disable_torque=True)
            except Exception:  # noqa: BLE001
                pass
        print("已断开，力矩已关")
    return 0


if __name__ == "__main__":
    sys.exit(main())
