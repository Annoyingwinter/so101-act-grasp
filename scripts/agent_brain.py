"""慢脑循环：记忆 -> 看 -> 决策 -> 安全过滤 -> 执行 -> 记录

默认只规划不执行（dry-run），加 --execute 才真的发 /api/target。

用法：
    # 纯观察（不需要模型，验证链路）
    python agent_brain.py --task observe --cycles 2

    # 接视觉模型（OpenAI 兼容接口，DeepSeek / 豆包 Ark / Qwen-VL 都行）
    set BRAIN_API_KEY=...
    python agent_brain.py --task "把夹爪移到笔记本上方" --backend openai \
        --base-url https://ark.cn-beijing.volces.com/api/v3 --model <endpoint-id> \
        --images both --execute

    # 本地 mock 演示抬臂顺序（默认不执行）
    python agent_brain.py --task raise --cycles 12 --mock
"""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ARM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARM / "scripts"))
from agent_memory import build_context, update_progress  # noqa: E402

CONSOLE = "http://127.0.0.1:8765"
LOGS = ARM / "outputs" / "logs"
FRAMES = ARM / "outputs" / "brain" / "frames"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MARGIN = 7.0
MAX_STEP = 8.0
LIFT_ORDER_ELBOW = 85.0

SYSTEM_PROMPT = """你是 SO-101 桌面机械臂的慢脑（约 0.7 Hz）。每次只看一眼、只下一个决定。
必须遵守记忆里的安全约束：先抬小臂再抬大臂；单步不超过 8 度；目标留 7 度限位余量。
只输出一个 JSON 对象，不要解释文字：
{"reason": "一句话理由", "action": "move|done|stop|observe", "joints": {"关节名": 绝对目标角度}, "note": "可选"}
没有把握就 action=observe；任务完成 action=done；发现异常 action=stop。
"""


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def http_json(path: str, payload=None, timeout=5.0):
    url = CONSOLE + path
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_bytes(path: str, timeout=6.0) -> bytes:
    with urllib.request.urlopen(CONSOLE + path, timeout=timeout) as r:
        return r.read()


def summarize_state(s) -> str:
    def fmt(d):
        return ", ".join(f"{k}={d.get(k, 0):.1f}" for k in JOINTS)
    return (
        f"present: {fmt(s['present'])}\n"
        f"target: {fmt(s['target'])}\n"
        f"speed={s.get('speed')} torque={s.get('torque')} "
        f"wrist_cam={s.get('camera', {}).get('ok')} "
        f"overhead_cam={s.get('overhead', {}).get('ok')}"
    )


def clamp_targets(requested: dict, present: dict, limits: dict) -> tuple[dict, list[str]]:
    notes = []
    out = {}
    for j, v in requested.items():
        if j not in present or j not in limits:
            notes.append(f"忽略未知关节 {j}")
            continue
        lo, hi = limits[j]
        lo, hi = lo + MARGIN, hi - MARGIN
        v = max(lo, min(hi, float(v)))
        delta = v - present[j]
        if abs(delta) > MAX_STEP:
            v = present[j] + (MAX_STEP if delta > 0 else -MAX_STEP)
            notes.append(f"{j} 单步限幅 {delta:+.1f}->{MAX_STEP if delta > 0 else -MAX_STEP:+.1f}")
        out[j] = round(v, 2)

    # 抬大臂前必须先抬小臂
    if "shoulder_lift" in out and out["shoulder_lift"] > present["shoulder_lift"] + 0.5:
        elbow = present["elbow_flex"]
        if elbow < LIFT_ORDER_ELBOW:
            out.pop("shoulder_lift")
            out["elbow_flex"] = round(min(LIFT_ORDER_ELBOW, elbow + MAX_STEP), 2)
            notes.append(f"先抬小臂：elbow {elbow:.1f}->{out['elbow_flex']:.1f}，本轮不动大臂")
    return out, notes


def mock_decide(task: str, state: dict, cycle: int) -> dict:
    p = state["present"]
    if "抬" in task or "raise" in task.lower():
        if p["elbow_flex"] < LIFT_ORDER_ELBOW:
            return {"reason": "先抬小臂", "action": "move",
                    "joints": {"elbow_flex": min(LIFT_ORDER_ELBOW, p["elbow_flex"] + 8)}}
        if p["shoulder_lift"] < -52:
            return {"reason": "再抬大臂", "action": "move",
                    "joints": {"shoulder_lift": p["shoulder_lift"] + 8}}
        return {"reason": "到目标", "action": "done"}
    if "扫" in task or "scan" in task.lower():
        pan = p["shoulder_pan"]
        seq = [pan - 10, pan + 20, pan - 20, pan + 10]
        if cycle < len(seq):
            return {"reason": "扫描", "action": "move", "joints": {"shoulder_pan": seq[cycle]}}
        return {"reason": "扫描完成", "action": "done"}
    if cycle == 0:
        return {"reason": "观察", "action": "observe"}
    return {"reason": "观察完成", "action": "done"}


def fetch_observation(cams: list[str], max_side: int, quality: int, timeout=5.0) -> dict:
    """一次请求拿状态 + 图（控制台已按 max_side 缩好、按帧缓存编码）。

    旧做法是 /api/state + /frame + /frame_overhead 三次请求，原尺寸 JPEG，彼此没有时间戳。
    """
    q = f"/api/observation?images={','.join(cams) or 'none'}&max_side={max_side}&quality={quality}"
    return http_json(q, timeout=timeout)


def wait_settled(planned: dict, timeout: float, tol: float = 1.0) -> dict:
    """以 ~20 Hz 轮询只含状态的观测，所有目标关节进入 ±tol° 就提前返回（原来固定睡 1.8 s）。"""
    deadline = time.time() + timeout
    st = fetch_observation([], 0, 70)["state"]
    while time.time() < deadline:
        if all(abs(st["present"][j] - v) <= tol for j, v in planned.items()):
            break
        time.sleep(0.05)
        st = fetch_observation([], 0, 70)["state"]
    return st


def openai_decide(task: str, state: dict, images: dict, cfg) -> dict:
    """images: {名字: base64 JPEG}，直接塞进 data URL，不再二次编码。"""
    content = [{"type": "text", "text":
                f"任务：{task}\n\n当前状态：\n{summarize_state(state)}\n\n"
                "给下一拍的动作。只输出 JSON。"}]
    for name, b64 in images.items():
        content.append({"type": "text", "text": f"图像：{name}"})
        image_url = {"url": f"data:image/jpeg;base64,{b64}"}
        if cfg.img_detail:
            image_url["detail"] = cfg.img_detail      # low 时多数接口按固定小额度计 token
        content.append({"type": "image_url", "image_url": image_url})

    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": build_context(1200) + "\n\n" + SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "temperature": 0.2,
        "max_tokens": 300,
    }
    req = urllib.request.Request(
        cfg.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {cfg.api_key}"},
    )
    with urllib.request.urlopen(req, timeout=45) as r:
        body = json.loads(r.read().decode("utf-8"))
    text = body["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"reason": f"模型未返回 JSON：{text[:80]}", "action": "observe"}
    return json.loads(m.group(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="observe")
    ap.add_argument("--cycles", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--hz", type=float, default=0.7)
    ap.add_argument("--execute", action="store_true", help="真的发 /api/target")
    ap.add_argument("--mock", action="store_true", help="本地规则决策，不调模型")
    ap.add_argument("--backend", choices=["mock", "openai"], default="mock")
    ap.add_argument("--base-url", default=os.environ.get("BRAIN_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--model", default=os.environ.get("BRAIN_MODEL", "deepseek-chat"))
    ap.add_argument("--api-key", default=os.environ.get("BRAIN_API_KEY", ""))
    ap.add_argument("--images", choices=["none", "wrist", "overhead", "both"], default="wrist")
    ap.add_argument("--speed", type=float, default=None, help="可选，先设速度再跑")
    ap.add_argument("--img-side", type=int, default=512,
                    help="发给模型的图长边像素（控制台端缩放），越小 token 越少、响应越快；0 = 原图")
    ap.add_argument("--img-quality", type=int, default=70)
    ap.add_argument("--img-detail", choices=["", "low", "high", "auto"], default="",
                    help="OpenAI 兼容接口的 image detail；low 省 token，不支持的接口留空")
    args = ap.parse_args()

    if args.speed:
        http_json("/api/config", {"speed": max(1.0, min(25.0, args.speed))})

    class Cfg:
        pass

    cfg = Cfg()
    cfg.base_url, cfg.model, cfg.api_key = args.base_url, args.model, args.api_key
    cfg.img_detail = args.img_detail
    cams = {"none": [], "wrist": ["wrist"], "overhead": ["overhead"],
            "both": ["wrist", "overhead"]}[args.images]

    LOGS.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"brain_{datetime.date.today():%Y%m%d}.jsonl"
    task_slug = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fa5]+", "_", args.task)[:24] or "task"
    task_name = f"brain_{task_slug}"
    update_progress(task_name, "active", f"慢脑启动：{args.task}（execute={args.execute}）")

    period = 1.0 / max(0.1, min(args.hz, 2.0))
    deadline = time.time() + args.seconds
    last_result = "无"
    stop_reason = ""
    cycle = 0

    while cycle < args.cycles and time.time() < deadline:
        t0 = time.time()
        try:
            obs = fetch_observation(cams, args.img_side, args.img_quality)
        except Exception as exc:
            stop_reason = f"控制台不可达：{exc}"
            break
        state = obs["state"]
        t_obs = time.time() - t0

        if state.get("torque") is not True and args.execute:
            stop_reason = "扭矩未使能，拒绝动作"
            break
        if not state.get("camera", {}).get("ok") and args.images in ("wrist", "both"):
            stop_reason = "腕部相机异常"
            break

        images = {}
        for name in cams:
            item = obs["images"].get(name) or {}
            if not item.get("jpeg_b64"):
                stop_reason = f"取帧失败：{name} 无图像（{item}）"
                break
            images[name] = item["jpeg_b64"]
        if stop_reason:
            break

        for name, b64 in images.items():
            (FRAMES / f"{datetime.datetime.now():%H%M%S}_{name}.jpg").write_bytes(base64.b64decode(b64))

        t_llm = time.time()

        try:
            if args.backend == "openai" and not args.mock:
                if not cfg.api_key:
                    stop_reason = "缺少 API key（BRAIN_API_KEY）"
                    break
                decision = openai_decide(args.task, state, images, cfg)
            else:
                decision = mock_decide(args.task, state, cycle)
        except urllib.error.HTTPError as exc:
            stop_reason = f"模型 HTTP {exc.code}: {exc.read()[:120].decode('utf-8', 'ignore')}"
            break
        except Exception as exc:
            stop_reason = f"模型调用失败：{exc}"
            break

        t_act = time.time()
        action = str(decision.get("action", "observe")).lower()
        requested = decision.get("joints") or {}
        planned, notes = clamp_targets(requested, state["present"], state["limits"]) if requested else ({}, [])
        executed, err = {}, 0.0

        if action == "move" and planned:
            if args.execute:
                try:
                    http_json("/api/target", {"joints": planned})
                    after = wait_settled(planned, timeout=min(1.8, period * 0.9))
                    moved = [j for j in planned]
                    err = max(abs(after["present"][j] - planned[j]) for j in moved) if moved else 0.0
                    if err > 3.0:
                        http_json("/api/stop", {})
                        stop_reason = f"不收敛（最大残差 {err:.1f}°），已冻结"
                except Exception as exc:
                    stop_reason = f"执行失败：{exc}"
                    break
            executed = planned

        rec = {
            "ts": now(), "cycle": cycle, "action": action,
            "timing_ms": {"obs": round(t_obs * 1000), "llm": round((t_act - t_llm) * 1000),
                          "skew": obs.get("skew_ms"),
                          "img_kb": round(sum(len(b) for b in images.values()) * 3 / 4 / 1024, 1)},
            "reason": decision.get("reason", ""),
            "requested": requested, "planned": planned, "executed": executed,
            "clamp_notes": notes, "err": round(err, 2),
            "present": {j: round(state["present"][j], 1) for j in JOINTS},
            "last_result": last_result, "execute": args.execute,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{rec['ts']}] #{cycle} {action} {decision.get('reason','')} "
              f"plan={planned} err={rec['err']} timing={rec['timing_ms']} {'| '.join(notes)}")
        last_result = f"{action} {planned} err={rec['err']}"

        if action in ("done", "stop"):
            stop_reason = stop_reason or ("任务完成" if action == "done" else decision.get("reason", "模型要求停止"))
            cycle += 1
            break
        if stop_reason:
            break
        cycle += 1
        time.sleep(max(0.0, period - (time.time() - t0)))

    status = "done" if stop_reason in ("", "任务完成") else "blocked"
    update_progress(task_name, status, stop_reason or "达到循环上限")
    print(f"\n结束：{stop_reason or '达到循环上限'}；日志 {log_path}")


if __name__ == "__main__":
    main()
