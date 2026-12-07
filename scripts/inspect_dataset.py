"""检查一个示教数据集：每条的时长、起止位形、夹爪开合、动作平滑度，并拼一张抽帧总览图。

    python E:\\arm\\scripts\\inspect_dataset.py grasp_part
输出：控制台表格 + E:\\arm\\datasets\\<name>\\inspect_overview.jpg
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

ALL = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
name = sys.argv[1]
root = Path(r"E:\arm\datasets") / name
ds = LeRobotDataset(f"local/{name}", root=root)
fps = ds.fps
print(f"{name}: {ds.meta.total_episodes} 条, {ds.meta.total_frames} 帧, {fps} fps, 任务 {list(ds.meta.tasks.index)}")

state = np.stack([np.asarray(x) for x in ds.hf_dataset["observation.state"]])
action = np.stack([np.asarray(x) for x in ds.hf_dataset["action"]])
epi = np.asarray(ds.hf_dataset["episode_index"])

print(f"{'ep':>2} {'秒':>5} | {'起始 pan/lift/elbow/wflex/roll/grip':^38} | {'结束':^38} | 夹爪最小 最大 | 最大单拍跳变 | 跟踪误差均值")
rows = []
for e in range(ds.meta.total_episodes):
    m = epi == e
    s, a = state[m], action[m]
    jump = np.abs(np.diff(a, axis=0)).max() if len(a) > 1 else 0
    track = np.abs(a[:-1] - s[1:]).mean() if len(a) > 1 else 0
    fmt = lambda v: "/".join(f"{x:5.0f}" for x in v)
    print(f"{e:>2} {m.sum() / fps:5.1f} | {fmt(s[0])} | {fmt(s[-1])} | {s[:, 5].min():5.0f} {s[:, 5].max():5.0f} | "
          f"{jump:6.1f}° | {track:5.1f}°")
    rows.append(e)

# 抽帧总览：每条取 起始 / 1/3 / 2/3 / 结束，腕部 + 俯视
keys = [k for k in ds.meta.camera_keys]
tiles = []
for e in range(ds.meta.total_episodes):
    idx = np.where(epi == e)[0]
    picks = [idx[0], idx[len(idx) // 3], idx[2 * len(idx) // 3], idx[-1]]
    row = []
    for i in picks:
        item = ds[int(i)]
        for k in keys:
            img = (item[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, (160, int(160 * img.shape[0] / img.shape[1])))
            img = cv2.resize(img, (160, 120))
            row.append(img)
    strip = np.hstack(row)
    cv2.putText(strip, f"ep{e}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(strip)
out = root / "inspect_overview.jpg"
cv2.imwrite(str(out), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
print("overview ->", out, "（每行：起始/三分之一/三分之二/结束，每格 " + " + ".join(keys) + "）")
