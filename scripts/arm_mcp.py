"""SO-101 MCP 服务：让 Claude / Cursor / 任何 MCP 客户端把机械臂当工具调用。

只是 arm_console.py 的薄壳——串口和相机仍由控制台独占，这里只走 HTTP：
    控制台（常驻，30 Hz 控制 + 30 Hz 读回 + 相机线程）  <-HTTP->  arm_mcp.py  <-stdio->  LLM 客户端

参考 IliaLarchenko/robot_MCP（SO-ARM100/101 + LeRobot + MCP）的做法，区别：
* 不另开串口，复用已有控制台的限位夹紧、速度限幅、回中位形；
* 图像由控制台按 max_side 缩放并按帧缓存编码，一次 /api/observation 拿到状态 + 两路图 + 时间戳；
* 本层再加一道 LLM 专用的安全阀：单次调用每个关节最多动 MAX_STEP_DEG。

运行（先启动控制台 start_console.bat）：
    uv run --no-project --with "mcp>=2,<3" python E:\\arm\\scripts\\arm_mcp.py
项目根 E:\\arm\\.mcp.json 已登记，Claude Code 在 E:\\arm 下打开即可看到 so101 工具。
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request

from mcp.server.mcpserver import Image, MCPServer   # mcp 2.x（1.x 叫 FastMCP）

CONSOLE = os.environ.get("ARM_CONSOLE", "http://127.0.0.1:8765")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_STEP_DEG = float(os.environ.get("ARM_MCP_MAX_STEP", "15"))   # 单次调用每关节最大变化
MAX_SPEED = 60.0

mcp = MCPServer("so101")


def _http(path: str, payload=None, timeout=8.0):
    data, headers = None, {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(CONSOLE + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # 控制台用 4xx + {"error": ...} 表示拒绝（前置条件不满足、技能只能干跑等）：原因要原样交给模型
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:
            body = {}
        return {"error": body.get("error") or f"HTTP {exc.code}"}
    except urllib.error.URLError as exc:
        raise RuntimeError(f"控制台 {CONSOLE} 不可达（先运行 E:\\arm\\start_console.bat）：{exc}") from exc


def _obs(cams: list[str], max_side: int = 512, quality: int = 70) -> dict:
    return _http(f"/api/observation?images={','.join(cams) or 'none'}"
                 f"&max_side={max_side}&quality={quality}")


def _compact(st: dict) -> dict:
    return {
        "present": st["present"], "target": st["target"], "torque": st["torque"],
        "moving": st.get("moving"), "speed": st.get("speed"),
        "present_age_ms": st.get("present_age_ms"), "limits": st.get("limits"),
    }


def _settle(planned: dict, timeout: float = 4.0, tol: float = 1.0) -> dict:
    deadline = time.time() + timeout
    st = _obs([])["state"]
    while time.time() < deadline:
        if all(abs(st["present"][j] - v) <= tol for j, v in planned.items()):
            break
        time.sleep(0.05)
        st = _obs([])["state"]
    return st


@mcp.tool()
def get_state() -> str:
    """读机械臂当前关节角（度，夹爪 0–100）、目标角、限位、力矩是否开启。约 10 ms，不含图像。"""
    return json.dumps(_compact(_obs([])["state"]), ensure_ascii=False)


@mcp.tool()
def observe(cameras: str = "wrist,overhead", max_side: int = 512) -> list:
    """一次拿到关节状态 + 相机图像（同一时刻，带时间戳）。

    cameras: "wrist"（夹爪上的腕部相机）、"overhead"（俯视桌面）或两者逗号分隔。
    max_side: 图像长边像素，默认 512；只需粗看时用 256 可省大量 token。
    """
    cams = [c.strip() for c in cameras.split(",") if c.strip() in ("wrist", "overhead")]
    o = _obs(cams, max(128, min(1280, int(max_side))))
    meta = {"state": _compact(o["state"]), "skew_ms": o.get("skew_ms"),
            "markers": o.get("markers"), "images": {}}
    out: list = []
    for cam in cams:
        item = o["images"].get(cam) or {}
        meta["images"][cam] = {k: item.get(k) for k in ("ok", "width", "height", "age_ms")}
        if item.get("jpeg_b64"):
            out.append(Image(data=base64.b64decode(item["jpeg_b64"]), format="jpeg"))
    return [json.dumps(meta, ensure_ascii=False), *out]


@mcp.tool()
def move_joints(joints: dict[str, float], relative: bool = True) -> str:
    """移动关节并等待到位（最多 4 s），返回到位后的实测角度。

    joints: {关节名: 角度}，关节名取 shoulder_pan / shoulder_lift / elbow_flex / wrist_flex /
            wrist_roll / gripper。relative=True 时为相对当前实测角的增量（推荐）。
    安全：每个关节单次最多变化 15°，超出部分被截断；控制台再按标定限位（留 7°）夹紧并限速。
    抬大臂（shoulder_lift 增大）前应先把 elbow_flex 抬到 85° 以上。
    """
    st = _obs([])["state"]
    present = st["present"]
    if not st["torque"]:
        return "拒绝：力矩未开启（手臂处于释放状态）。"
    planned, notes = {}, []
    for j, v in joints.items():
        if j not in JOINTS:
            notes.append(f"忽略未知关节 {j}")
            continue
        goal = present[j] + float(v) if relative else float(v)
        delta = goal - present[j]
        if abs(delta) > MAX_STEP_DEG:
            goal = present[j] + (MAX_STEP_DEG if delta > 0 else -MAX_STEP_DEG)
            notes.append(f"{j} 截断 {delta:+.1f}° -> {goal - present[j]:+.1f}°")
        planned[j] = round(goal, 2)
    if not planned:
        return "没有可执行的关节。" + "；".join(notes)
    after = _http("/api/target", {"joints": planned, "relative": False})
    clamped = {j: after["target"][j] for j in planned}      # 控制台限位夹紧后的实际目标
    st2 = _settle(clamped)
    err = {j: round(st2["present"][j] - clamped[j], 2) for j in clamped}
    return json.dumps({"target": clamped, "present": {j: st2["present"][j] for j in clamped},
                       "residual_deg": err, "notes": notes}, ensure_ascii=False)


@mcp.tool()
def home() -> str:
    """回到 home_pose.json 记录的固定回中位形。"""
    st = _http("/api/home", {})
    return json.dumps({"target": st["target"]}, ensure_ascii=False)


@mcp.tool()
def stop() -> str:
    """立即冻结：目标设为当前实测角，停掉预设动作序列和视觉伺服。出现异常先调这个。"""
    _http("/api/servo", {"action": "stop"})
    st = _http("/api/stop", {})
    return json.dumps({"present": st["present"]}, ensure_ascii=False)


@mcp.tool()
def set_speed(deg_per_s: float) -> str:
    """设置最大关节速度（5–60 °/s）。"""
    st = _http("/api/config", {"speed": max(5.0, min(MAX_SPEED, float(deg_per_s)))})
    return f"speed={st['speed']}"


@mcp.tool()
def detect_objects(cls: str = "", conf: float = 0.3) -> str:
    """在腕部相机当前帧上跑 YOLOv8n（COCO 80 类，CPU 约 73 ms）。cls 留空 = 全部类别。

    返回每个目标的类别、置信度、归一化中心 (u, v) 和像素框。
    """
    r = _http("/api/detect", {"conf": conf, "cls": cls})
    return json.dumps(r, ensure_ascii=False)


@mcp.tool()
def aim_camera(source: str = "marker", cls: str = "", marker_id: int | None = None) -> str:
    """启动控制台的 30 Hz 视觉伺服，把目标挪到腕部相机画面中心（约 3 s 收敛）。

    source: "marker"（ArUco 标记）或 "class"（YOLO 类别，需给 cls）。完成后用 get_state 看结果。
    """
    body = {"action": "aim", "source": source}
    if cls:
        body["cls"] = cls
    if marker_id is not None:
        body["id"] = marker_id
    r = _http("/api/servo", body)
    if "error" in r:
        return f"失败：{r['error']}"
    return json.dumps({"aimed": r.get("aimed"), "servo": r.get("servo")}, ensure_ascii=False)


@mcp.tool()
def list_skills() -> str:
    """列出可用的学习型技能（skills.json 登记的 ACT/SmolVLA 等策略）及当前运行状态。"""
    return json.dumps(_http("/api/skills"), ensure_ascii=False)


@mcp.tool()
def run_skill(name: str, dry_run: bool = False, max_seconds: float = 0) -> str:
    """运行一个学习型技能（如抓取），阻塞到结束，返回结果。

    技能只在熟悉的起点可靠：通常先用 aim_camera 把目标对到腕部画面中心、移到技能要求的起始位形，
    不满足前置条件会直接拒绝并说明原因。dry_run=True 只推理不动作，用来先检查策略输出是否合理
    （first_delta/max_delta 过大说明标定或画面不匹配）。max_seconds=0 用技能默认时长。
    结果字段：phase（done/aborted/failed）、message、success（按夹爪开度判断是否抓住）。
    """
    body = {"action": "run", "name": name, "dry_run": dry_run}
    if max_seconds > 0:
        body["max_seconds"] = max_seconds
    r = _http("/api/skill", body)
    if "error" in r:
        return f"拒绝：{r['error']}"
    deadline = time.time() + 180 + (max_seconds or 60)        # 首次加载 SmolVLA 在 CPU 上要几十秒
    st = r
    while time.time() < deadline:
        time.sleep(0.5)
        st = _http("/api/skills")["status"]
        if st.get("phase") in ("done", "aborted", "failed"):
            break
    else:
        _http("/api/skill", {"action": "stop"})
        st["message"] = "MCP 等待超时，已停止"
    return json.dumps(st, ensure_ascii=False)


@mcp.tool()
def watch(seconds: float = 2.0) -> str:
    """服务端以 10 Hz 观察腕部画面 N 秒，返回运动强度摘要（不传图，几乎不耗 token）。"""
    return json.dumps(_http(f"/api/watch?seconds={max(0.2, min(10.0, seconds))}&hz=10",
                            timeout=15), ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()
