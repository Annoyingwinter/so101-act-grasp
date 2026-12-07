"""终端里按键录示教（控制台必须在跑：start_console.bat）。

    python E:\\arm\\scripts\\record_demos.py --name grasp_part --task "pick up the printed part" ^
        --episodes 50 --cameras wrist            # 或 wrist,overhead

按键：
    空格   开始 / 结束并保存当前这条
    d      丢弃当前这条（录坏了）
    t      主臂跟随 开/关（关掉后从臂冻结在当前位置）
    h      回中（会先关跟随）
    q      收尾退出（finalize 数据集）

建议流程（每条）：开跟随 -> 用主臂把从臂带到**固定的起始位形** -> 空格开始 -> 抓取 -> 空格保存 ->
           手动把物体换个位置 / 角度。每 10 条换一次桌布、灯光或背景（见 docs/06_示教录制.md）。
"""
import argparse
import json
import msvcrt
import sys
import time
import urllib.error
import urllib.request

C = "http://127.0.0.1:8765"


def api(action=None, **kw):
    if action is None:
        req = urllib.request.Request(C + "/api/record")
    else:
        req = urllib.request.Request(C + "/api/record", data=json.dumps({"action": action, **kw}).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return {"error": json.loads(exc.read() or b"{}").get("error", f"HTTP {exc.code}")}


def post(path, body):
    req = urllib.request.Request(C + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


_last = {"key": None, "t": 0.0}


def show(st, extra=""):
    """状态有变化才打印新的一行（终端窄时 \\r 覆盖会折行刷屏）；录制中每秒更新一次帧数。"""
    if "error" in st:
        line, key = f"!! {st['error']}", st["error"]
    else:
        rec = "● 录制" if st.get("recording") else ("… 保存中" if st.get("saving") else
               (f"↻ 追主臂 差{st.get('handover_gap')}°" if st.get("handover") else "○ 待机"))
        line = (f"{rec} 跟随{'开' if st.get('teleop') else '关'} 已存{st.get('episodes')}条 "
                f"本条{st.get('frames')}帧 丢{st.get('dropped')} | {st.get('message', '')}")
        key = (rec, st.get("teleop"), st.get("episodes"), st.get("message"), st.get("dropped"))
    now = time.time()
    if key == _last["key"] and not (st.get("recording") and now - _last["t"] > 1.0):
        return
    _last.update(key=key, t=now)
    print((line + extra)[:90], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--cameras", default="wrist", help="wrist 或 wrist,overhead")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()

    cams = {c: c for c in a.cameras.split(",")}
    if "overhead" in cams:
        cams = {("top" if k == "overhead" else k): v for k, v in cams.items()}
    st = api("open", name=a.name, task=a.task, cameras=cams, fps=a.fps)
    if "error" in st:
        print("打开失败：", st["error"])
        return 1
    print(f"数据集 {st['root']}  任务「{a.task}」  相机 {cams}")
    print("空格=开始/保存  d=丢弃  t=跟随开关  h=回中  q=收尾退出")
    print("每条：按 h（两臂都自动回中，手先离开主臂）→ 扶住主臂按 t（放开主臂力矩、开跟随）→ 空格开始\n")
    try:
        while True:
            st = api()
            show(st)
            if st.get("episodes", 0) >= a.episodes and not st.get("recording"):
                print(f"\n已录满 {a.episodes} 条")
                break
            if not msvcrt.kbhit():
                time.sleep(0.15)
                continue
            k = msvcrt.getwch().lower()
            if k == " ":
                show(api("save") if st.get("recording") else api("start"))
                time.sleep(0.6)
            elif k == "d":
                show(api("discard"))
                time.sleep(0.6)
            elif k == "t":
                show(api("teleop", on=not st.get("teleop")))
                time.sleep(0.6)
            elif k == "h":                       # 从臂回中 + 主臂通电自动走到同一位形
                api("teleop", on=False)
                post("/api/home", {})
                show(api("align_leader"))
            elif k == "q":
                break
    finally:
        st = api("close")
        print("\n" + (st.get("message") or st.get("error", "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
