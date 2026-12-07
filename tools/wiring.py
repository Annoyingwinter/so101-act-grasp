"""自动识别接线：哪个串口是主臂、哪个是从臂，腕部 / 俯视相机现在是第几号，然后写进 LeLab 的机器人配置。

换了 USB 口、把转接板接到另一条臂上、相机插拔导致编号变化，都不用手改配置：start_lelab.bat 每次启动前跑一遍。

识别方法：
  * 机械臂：每个串口逐个读 6 个舵机里存的 Homing_Offset，和主臂 / 从臂标定文件逐个比对。
    认的是"臂本身"，和插哪个口、用哪块转接板都无关。只读，不通电。
    舵机都不回应（臂没上电 / 舵机线没插）时，退回按转接板序列号猜，并标"未验证"。
  * 相机：按设备名找（configs/wiring.json 里写"配置里的相机名 -> 设备名"），
    编号按 LeLab 实际用的后端（LELAB_WINDOWS_CAMERA_BACKEND，MSMF 或 DSHOW）的枚举顺序算。

    python E:\\arm\\tools\\wiring.py            # 只看，不改
    python E:\\arm\\tools\\wiring.py --apply    # 写进 LeLab 配置（旧的备份成 <name>.json.bak）

必须在 LeLab / arm_console 都没开的时候跑：它们开着时串口被占，读不到。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / "configs" / "wiring.json"
LEROBOT_HOME = Path.home() / ".cache" / "huggingface" / "lerobot"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CH343 = (0x1A86, 0x55D3)

DEFAULT_CONFIG = {
    "lelab_profile": "so101",
    "_cameras": "LeLab 配置里的相机名 -> Windows 里的设备名（设备管理器 / 相机列表里看到的名字）",
    "cameras": {"wrist": "USB Camera", "top": "2MP USB Camera"},
    "_adapters": "只在舵机不回应时用来猜：转接板序列号 -> 臂",
    "adapters": {"5B79050094": "leader", "5B79050540": "follower"},
}


def load_config() -> dict:
    if not CONFIG.exists():
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
    return json.loads(CONFIG.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 机械臂
def serial_ports() -> list:
    from serial.tools import list_ports

    return [p for p in list_ports.comports() if (p.vid, p.pid) == CH343]


def read_homing_offsets(port: str) -> tuple[dict[str, int], str | None]:
    """{joint: Homing_Offset} for the motors that answered, plus an error for a busy/broken port."""
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    motors = {n: Motor(i, "sts3215", MotorNormMode.DEGREES) for i, n in enumerate(JOINTS, 1)}
    bus = SerialMotorsBus(port=port, motors=motors)
    try:
        bus.connect(handshake=False)
    except Exception as e:  # noqa: BLE001
        return {}, f"打不开（被 LeLab / 控制台占用？）：{e}"
    found = {}
    try:
        for n in JOINTS:
            try:
                found[n] = int(bus.read("Homing_Offset", n, normalize=False))
            except Exception:  # noqa: BLE001 - this motor didn't answer
                pass
    finally:
        try:
            bus.disconnect(disable_torque=False)
        except Exception:  # noqa: BLE001
            pass
    return found, None


def calibration_offsets(path: Path) -> dict[str, int]:
    cal = json.loads(path.read_text(encoding="utf-8"))
    return {n: int(cal[n]["homing_offset"]) for n in JOINTS if n in cal}


def match_score(found: dict[str, int], expected: dict[str, int]) -> int:
    return sum(1 for n, v in found.items() if n in expected and abs(v - expected[n]) <= 1)


def detect_arms(profile: dict, cfg: dict) -> tuple[dict[str, str], list[str]]:
    """Returns ({"leader": "COM3", "follower": "COM7"}, report lines)."""
    expected = {
        "leader": calibration_offsets(LEROBOT_HOME / "calibration" / "teleoperators" / "so_leader" / profile["leader_config"]),
        "follower": calibration_offsets(LEROBOT_HOME / "calibration" / "robots" / "so_follower" / profile["follower_config"]),
    }
    roles: dict[str, str] = {}
    lines = []
    guesses: dict[str, str] = {}
    for p in serial_ports():
        found, err = read_homing_offsets(p.device)
        if err:
            lines.append(f"  {p.device}（转接板 {p.serial_number}）：{err}")
            continue
        if not found:
            role = cfg.get("adapters", {}).get(p.serial_number or "")
            lines.append(f"  {p.device}（转接板 {p.serial_number}）：舵机全都没回应——这条臂没上电，或舵机线没插到转接板上"
                         + (f"；按序列号猜是{zh(role)}（未验证）" if role else ""))
            if role:
                guesses[role] = p.device
            continue
        scores = {r: match_score(found, e) for r, e in expected.items()}
        best = max(scores, key=scores.get)
        if scores[best] >= 4 and scores[best] > min(scores.values()):
            if best in roles:
                lines.append(f"  {p.device}：也像{zh(best)}（{scores}），和 {roles[best]} 冲突，忽略")
                continue
            roles[best] = p.device
            lines.append(f"  {p.device}（转接板 {p.serial_number}）= {zh(best)}：{scores[best]}/6 个舵机的标定偏移对得上，"
                         f"{len(found)}/6 个舵机回应")
        else:
            lines.append(f"  {p.device}：{len(found)} 个舵机回应，但和两份标定都对不上（{scores}）——是不是换了别的臂？")
    for role, dev in guesses.items():
        if role not in roles and dev not in roles.values():
            roles[role] = dev
    if not serial_ports():
        lines.append("  没找到 CH343 转接板（两条臂的 USB 线都没插？）")
    return roles, lines


def zh(role: str | None) -> str:
    return {"leader": "主臂", "follower": "从臂"}.get(role or "", str(role))


# ------------------------------------------------------------------ 相机
def camera_names(backend: str) -> list[str] | None:
    if backend == "MSMF":
        sys.path.insert(0, str(HERE.parent / "leLab"))
        from lelab.utils.camera_backend import msmf_camera_names

        return msmf_camera_names()
    from pygrabber.dshow_graph import FilterGraph

    return FilterGraph().get_input_devices()


def detect_cameras(cfg: dict, backend: str) -> tuple[dict[str, int], list[str]]:
    names = camera_names(backend) or []
    lines = [f"  {backend} 枚举顺序：" + ("，".join(f"{i}={n}" for i, n in enumerate(names)) or "（没有相机）")]
    found = {}
    for role, device in cfg.get("cameras", {}).items():
        hits = [i for i, n in enumerate(names) if n == device]
        if len(hits) == 1:
            found[role] = hits[0]
        elif len(hits) > 1:
            lines.append(f"  {role}：有 {len(hits)} 个叫「{device}」的相机，分不清，不改")
        else:
            lines.append(f"  {role}：没找到「{device}」（没插？）")
    return found, lines


# ------------------------------------------------------------------ 主流程
def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="把识别结果写进 LeLab 机器人配置")
    args = ap.parse_args()

    cfg = load_config()
    prof_path = LEROBOT_HOME / "robots" / f"{cfg['lelab_profile']}.json"
    profile = json.loads(prof_path.read_text(encoding="utf-8"))
    # 默认和 start_lelab.bat 一致（它设了 MSMF）；单独在命令行跑时不用再手动设环境变量
    backend = os.environ.get("LELAB_WINDOWS_CAMERA_BACKEND", "MSMF").strip().upper() or "MSMF"

    print(f"== 接线识别（LeLab 配置 {prof_path.name}，相机后端 {backend}）")
    print("机械臂：")
    arms, lines = detect_arms(profile, cfg)
    print("\n".join(lines))
    print("相机：")
    cams, lines = detect_cameras(cfg, backend)
    print("\n".join(lines))

    new = json.loads(json.dumps(profile))
    changes, problems = [], []
    for role, key in (("leader", "leader_port"), ("follower", "follower_port")):
        if role in arms:
            if new[key] != arms[role]:
                changes.append(f"{zh(role)}串口 {new[key] or '（空）'} -> {arms[role]}")
                new[key] = arms[role]
        else:
            problems.append(f"{zh(role)}没识别出来，串口保持 {new[key] or '（空）'}")
    for cam in new.get("cameras", []):
        if cam["name"] in cams:
            if cam.get("camera_index") != cams[cam["name"]]:
                changes.append(f"相机 {cam['name']} 编号 {cam.get('camera_index')} -> {cams[cam['name']]}")
                cam["camera_index"] = cams[cam["name"]]
        else:
            problems.append(f"配置里的相机 {cam['name']} 现在找不到，编号保持 {cam.get('camera_index')}——录制会开错相机或打不开")

    print("结果：")
    for c in changes or ["  配置和现在的接线一致，不用改"]:
        print(("  要改：" if changes else "") + c)
    for p in problems:
        print("  ⚠ " + p)
    if changes and args.apply:
        shutil.copy2(prof_path, prof_path.with_name(prof_path.name + ".bak"))
        prof_path.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {prof_path}（旧的在 {prof_path.name}.bak）")
    elif changes:
        print("（只看了，没写。加 --apply 写进去）")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
