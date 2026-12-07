"""数据清洗流水线：若干个原始录制数据集 -> 一个干净的训练数据集。

只做**确定性**处理（训练和推理都要一致的那部分）：
  1. 俯视图裁到标准桌面框（各原始数据集录制时的裁剪框可以不同，统一换算到同一个框、同一个尺寸）；
  2. 去掉每条开头/结尾的静止段（只留 0.3 s）；
  3. 质检：太短、单拍跳变过大、跟踪误差过大、夹爪没动过（没抓）的条目剔除；
  4. 给每条打标签：起始方式 rest（从收臂位开始）/ hover（从悬空开始）。
随机增强（随机裁剪、调色、光照、模糊…）**不**写进数据，训练时在线做，见 configs/augment_preset.json。

    python E:\\arm\\scripts\\prepare_dataset.py --sources grasp_part --dst grasp_cyl_clean
    # 明天录了 grasp_cyl_raw 之后，再跑一次就只追加新条目：
    python E:\\arm\\scripts\\prepare_dataset.py --sources grasp_part,grasp_cyl_raw --dst grasp_cyl_clean
    # 只要从收臂位开始的条目：
    python E:\\arm\\scripts\\prepare_dataset.py --sources grasp_part --dst grasp_cyl_rest --start-mode rest
    # 只要腕部相机（双相机旧数据集的俯视会被丢掉，于是能和只录腕部的新数据集混用）：
    python E:\\arm\\scripts\\prepare_dataset.py --sources grasp_part,grasp_cyl_raw --dst grasp_cyl_v1 --start-mode hover --cameras wrist
    # 几批原始数据录的任务描述不一致时，清洗集里统一成一句（原始数据不动）：
    python E:\\arm\\scripts\\prepare_dataset.py --sources a,b --dst X --cameras wrist --task "pick up the gray cube and place it in the black ring"

每条在单独的子进程里写（SVT-AV1 编码器很吃内存，本机只有 ~4 GB 空闲，同一进程连写多条会 OOM）。
产物：<dst>/clean_manifest.json（来源 -> 新序号、裁剪窗口、标签、质检数）、<dst>/clean_report.md、arm_capture.json。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(r"E:\arm\datasets")
# LeLab（官方控制台）录的数据集在 LeRobot 默认缓存 local/<名字>_<时间戳>，--sources 直接写那个名字即可
LELAB_LOCAL = Path.home() / ".cache" / "huggingface" / "lerobot" / "local"


def src_root(name: str) -> Path:
    """原始数据集目录：先找 E:\\arm\\datasets，再找 LeLab 的缓存目录。"""
    for base in (BASE, LELAB_LOCAL):
        if (base / name / "meta" / "info.json").exists():
            return base / name
    return BASE / name
TOP = "observation.images.top"
STD_ROI = (0.05, 0.05, 0.555, 0.53)       # 标准桌面框（全幅归一化），2026-11-17 定：去掉下方镜面和右侧地毯
STD_TOP_HW = (192, 360)                   # 标准俯视尺寸（高, 宽），偶数
FPS = 30
KEEP_IDLE_S = 0.3
MOVE_DEG = 0.8                            # 动作单拍变化 > 0.8° 视为在动

# 质检阈值
MIN_LEN_S = 3.0
MAX_JUMP_DEG = 15.0                       # 动作单拍跳变
MAX_TRACK_DEG = 5.0                       # |action[t] - state[t+1]| 平均
# 夹爪开合幅度，太小 = 没抓。灰圆柱很粗：悬空起步的条目夹爪本来就张着（~44），夹住只合到 ~35，
# 幅度只有 9，所以阈值不能是 10（2026-11-18 ep3/ep5 被误剔，抽帧确认是成功抓放）。换细物体时再调。
MIN_GRIP_RANGE = 5.0


def load_arrays(name: str):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{name}", root=src_root(name))
    st =np.stack([np.asarray(x) for x in ds.hf_dataset["observation.state"]]).astype(np.float32)
    ac = np.stack([np.asarray(x) for x in ds.hf_dataset["action"]]).astype(np.float32)
    ep = np.asarray(ds.hf_dataset["episode_index"])
    return ds, st, ac, ep


def analyse(st: np.ndarray, ac: np.ndarray) -> dict:
    v = np.abs(np.diff(ac, axis=0)).max(1) if len(ac) > 1 else np.zeros(0)
    mv = np.where(v > MOVE_DEG)[0]
    keep = int(KEEP_IDLE_S * FPS)
    if len(mv):
        a, b = max(0, mv[0] - keep), min(len(ac), mv[-1] + 2 + keep)
    else:
        a, b = 0, len(ac)
    s, c = st[a:b], ac[a:b]
    jump = float(np.abs(np.diff(c, axis=0)).max()) if len(c) > 1 else 0.0
    track = float(np.abs(c[:-1] - s[1:]).mean()) if len(c) > 1 else 0.0
    grip = float(s[:, 5].max() - s[:, 5].min())
    start_mode = "rest" if (st[0, 1] < -90 and st[0, 5] < 10) else "hover"
    reasons = []
    if (b - a) / FPS < MIN_LEN_S:
        reasons.append(f"太短 {(b - a) / FPS:.1f}s")
    if jump > MAX_JUMP_DEG:
        reasons.append(f"单拍跳变 {jump:.1f}°")
    if track > MAX_TRACK_DEG:
        reasons.append(f"跟踪误差 {track:.1f}°")
    if grip < MIN_GRIP_RANGE:
        reasons.append(f"夹爪幅度 {grip:.0f}（没抓）")
    return {"start": int(a), "end": int(b), "orig_len": int(len(ac)), "trimmed_head_s": round(a / FPS, 2),
            "trimmed_tail_s": round((len(ac) - b) / FPS, 2), "len_s": round((b - a) / FPS, 2),
            "max_jump": round(jump, 1), "track_err": round(track, 2), "grip_range": round(grip, 1),
            "start_mode": start_mode, "reject": reasons}


def top_crop_box(src_cap: dict, src_hw: tuple[int, int], roi=STD_ROI) -> tuple[int, int, int, int]:
    """标准框在源数据集俯视图里的像素框。源图 = 录制时的裁剪框缩放后的画面。"""
    old = src_cap["overhead_roi"]
    if not (roi[0] >= old[0] - 1e-6 and roi[1] >= old[1] - 1e-6 and roi[2] <= old[2] + 1e-6 and roi[3] <= old[3] + 1e-6):
        raise SystemExit(f"标准框 {roi} 超出源数据集录制时的裁剪框 {old}：缺的画面没录到")
    h, w = src_hw
    fx = lambda x: (x - old[0]) / (old[2] - old[0]) * w
    fy = lambda y: (y - old[1]) / (old[3] - old[1]) * h
    return int(round(fx(roi[0]))), int(round(fy(roi[1]))), int(round(fx(roi[2]))), int(round(fy(roi[3])))


# ---------------------------------------------------------------- 子进程：写一条
def write_one(src: str, ep: int, a: int, b: int, dst: str, meta: dict, cams: str = "all", task: str = ""):
    import cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{src}", root=src_root(src))
    keep = None if cams == "all" else {f"observation.images.{c}" for c in cams.split(",")}
    feats = {k: dict(v) for k, v in ds.features.items()
             if (k.startswith("observation.") or k == "action")
             and (keep is None or k not in ds.meta.camera_keys or k in keep)}
    if keep is not None and not keep <= set(feats):
        raise SystemExit(f"{src} 缺少相机 {sorted(keep - set(feats))}")
    has_top = TOP in feats
    box = None
    if has_top:   # 俯视裁剪要知道录制时的裁剪框；只有控制台录的数据集才有 arm_capture.json
        cap = json.loads((src_root(src) / "arm_capture.json").read_text(encoding="utf-8"))
        box = top_crop_box(cap, tuple(ds.features[TOP]["shape"][:2]))

    if has_top:
        feats[TOP] = {**feats[TOP], "shape": (*STD_TOP_HW, 3)}
    root = BASE / dst
    if (root / "meta" / "info.json").exists():
        out = LeRobotDataset.resume(repo_id=f"local/{dst}", root=root, image_writer_threads=0)
        want = {k: tuple(v["shape"]) for k, v in feats.items()}
        have = {k: tuple(out.features[k]["shape"]) for k in want if k in out.features}
        extra = sorted(k for k in out.features if k.startswith("observation.") and k not in want)
        if want != have or extra:
            raise SystemExit(f"特征不一致：清洗集 {have}（多出 {extra}）vs 本条 {want}；相机组合不同要用 --cameras 统一")
    else:
        out = LeRobotDataset.create(repo_id=f"local/{dst}", fps=FPS, features=feats, root=root,
                                    robot_type="so101_follower", use_videos=True, image_writer_threads=0)

    idx = np.where(np.asarray(ds.hf_dataset["episode_index"]) == ep)[0][a:b]
    for i in idx:
        item = ds[int(i)]
        frame = {"task": task or item["task"]}
        for k in feats:
            v = item[k]
            if k in ds.meta.camera_keys:
                img = (v.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                if k == TOP:
                    x0, y0, x1, y1 = box
                    img = cv2.resize(img[y0:y1, x0:x1], (STD_TOP_HW[1], STD_TOP_HW[0]), interpolation=cv2.INTER_AREA)
                frame[k] = np.ascontiguousarray(img)
            else:
                frame[k] = v.numpy().astype(np.float32)
        out.add_frame(frame)
    out.save_episode(parallel_encoding=False)
    out.finalize()
    new_index = out.meta.total_episodes - 1

    man_path = root / "clean_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {"episodes": []}
    man["episodes"].append({"src": src, "src_episode": ep, "clean_episode": new_index, **meta})
    man.update(std_roi=list(STD_ROI), std_top_hw=list(STD_TOP_HW), updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"OK {src}#{ep} -> {dst}#{new_index} ({len(idx)} 帧)")


# ---------------------------------------------------------------- 主流程
def main():
    sys.stdout.reconfigure(encoding="utf-8")   # python -I 不认 PYTHONIOENCODING，控制台默认 cp1252 打不出中文
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="")
    ap.add_argument("--dst", default="")
    ap.add_argument("--start-mode", choices=["all", "rest", "hover"], default="all")
    ap.add_argument("--dry-run", action="store_true", help="只出质检报告，不写数据")
    ap.add_argument("--cameras", default="all", help="all，或逗号分隔的相机短名（wrist、wrist,top），其余相机丢掉")
    ap.add_argument("--task", default="", help="统一改写任务描述（原始数据集里录的描述不一致时用）；不给就沿用原描述")
    ap.add_argument("--one", nargs=4, metavar=("SRC", "EP", "A", "B"), help=argparse.SUPPRESS)
    ap.add_argument("--meta", default="{}", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.one:
        src, ep, a, b = args.one
        write_one(src, int(ep), int(a), int(b), args.dst, json.loads(args.meta), args.cameras, args.task)
        return

    sources = [s for s in args.sources.split(",") if s]
    root = BASE / args.dst
    man_path = root / "clean_manifest.json"
    done = set()
    if man_path.exists():
        done = {(e["src"], e["src_episode"]) for e in json.loads(man_path.read_text(encoding="utf-8"))["episodes"]}
    elif root.exists():
        raise SystemExit(f"{root} 存在但没有 clean_manifest.json，不是本工具生成的，先挪走")

    plan, report = [], []
    for src in sources:
        _, st, ac, ep = load_arrays(src)
        for e in range(int(ep.max()) + 1):
            m = ep == e
            r = analyse(st[m], ac[m])
            r.update(src=src, src_episode=e)
            status = ("已处理" if (src, e) in done else
                      "剔除：" + "；".join(r["reject"]) if r["reject"] else
                      f"跳过（start={r['start_mode']}）" if args.start_mode not in ("all", r["start_mode"]) else
                      "写入")
            r["status"] = status
            report.append(r)
            if status == "写入":
                plan.append(r)

    lines = [f"# 清洗报告 {args.dst}  ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"标准俯视框 {STD_ROI} -> {STD_TOP_HW[1]}x{STD_TOP_HW[0]}；首尾静止只留 {KEEP_IDLE_S}s；"
             f"质检：≥{MIN_LEN_S}s、单拍跳变 ≤{MAX_JUMP_DEG}°、跟踪误差 ≤{MAX_TRACK_DEG}°、夹爪幅度 ≥{MIN_GRIP_RANGE}", "",
             "| 来源 | 起始 | 原长 s | 剪头 s | 剪尾 s | 新长 s | 跳变° | 跟踪° | 夹爪幅度 | 结果 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in report:
        lines.append(f"| {r['src']}#{r['src_episode']} | {r['start_mode']} | {r['orig_len'] / FPS:.1f} | "
                     f"{r['trimmed_head_s']} | {r['trimmed_tail_s']} | {r['len_s']} | {r['max_jump']} | "
                     f"{r['track_err']} | {r['grip_range']} | {r['status']} |")
    print("\n".join(lines))
    if args.dry_run or not plan:
        print("\n(未写入)" if args.dry_run else "\n没有需要写入的新条目")
        return

    env = dict(os.environ, HF_HUB_OFFLINE="1")   # 目录由第一条的 LeRobotDataset.create 建（它要求目录不存在）
    for r in plan:
        meta = {k: r[k] for k in ("start_mode", "len_s", "trimmed_head_s", "trimmed_tail_s", "max_jump",
                                  "track_err", "grip_range")}
        cmd = [sys.executable, os.path.abspath(__file__), "--dst", args.dst, "--meta", json.dumps(meta),
               "--cameras", args.cameras, "--task", args.task,
               "--one", r["src"], str(r["src_episode"]), str(r["start"]), str(r["end"])]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok = [l for l in p.stdout.splitlines() if l.startswith("OK ")]
        if p.returncode != 0 or not ok:
            tail = "\n".join((p.stderr or "").splitlines()[-8:])
            raise SystemExit(f"{r['src']}#{r['src_episode']} 写入失败 (exit {p.returncode})：\n{tail}")
        print(ok[0], flush=True)

    (root / "clean_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cap = {"cameras": {"wrist": "wrist", "top": "overhead"},
           "shapes": {"wrist": [480, 640], "top": list(STD_TOP_HW)},
           "overhead_roi": list(STD_ROI), "fps": FPS,
           "note": "清洗集：俯视已裁到标准桌面框并缩放到 shapes.top；推理时控制台裁剪框须等于 overhead_roi，"
                   "skill_runner 会把俯视画面缩放到策略输入尺寸。"}
    if args.cameras != "all":
        names = args.cameras.split(",")
        cap["cameras"] = {k: v for k, v in cap["cameras"].items() if k in names}
        cap["shapes"] = {k: v for k, v in cap["shapes"].items() if k in names}
        if "top" not in names:
            cap.pop("overhead_roi")
            cap["note"] = "清洗集：只含腕部相机。"
    (root / "arm_capture.json").write_text(json.dumps(cap, ensure_ascii=False, indent=2), encoding="utf-8")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    print(f"\n完成：{root}，共 {len(man['episodes'])} 条")


if __name__ == "__main__":
    main()
