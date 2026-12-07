"""把已录数据集的俯视画面裁到新的桌面框，生成一个新数据集（原数据集不动）。

新框必须落在录制时的旧框里面（全幅归一化坐标），否则缺的那部分画面根本没录。

    python E:\\arm\\scripts\\recrop_dataset.py grasp_part grasp_cyl --roi 0.05,0.05,0.555,0.53

腕部图原样搬过去（会重新编码一次视频）；arm_capture.json 写入新框，之后用
record_demos.py --name grasp_cyl 续录时，控制台裁剪框必须与之一致。
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--roi", required=True, help="新俯视框 x0,y0,x1,y1（全幅归一化）")
ap.add_argument("--key", default="observation.images.top")
ap.add_argument("--episode", type=int, default=None,
                help="只处理这一条（目标已存在则续写）。本机内存紧时每条一个进程跑，SVT-AV1 编码器很吃内存")
a = ap.parse_args()

base = Path(r"E:\arm\datasets")
src_cap = json.loads((base / a.src / "arm_capture.json").read_text(encoding="utf-8"))
old = src_cap["overhead_roi"]
new = [float(v) for v in a.roi.split(",")]
if not (new[0] >= old[0] - 1e-6 and new[1] >= old[1] - 1e-6 and new[2] <= old[2] + 1e-6 and new[3] <= old[3] + 1e-6):
    raise SystemExit(f"新框 {new} 不在录制时的旧框 {old} 里面")

src = LeRobotDataset(f"local/{a.src}", root=base / a.src)
oh, ow = src.features[a.key]["shape"][:2]
u0, v0 = (new[0] - old[0]) / (old[2] - old[0]), (new[1] - old[1]) / (old[3] - old[1])
u1, v1 = (new[2] - old[0]) / (old[2] - old[0]), (new[3] - old[1]) / (old[3] - old[1])
px = [int(round(u0 * ow)), int(round(v0 * oh)), int(round(u1 * ow)), int(round(v1 * oh))]
px[2] -= (px[2] - px[0]) % 2          # 宽高取偶数：yuv420 视频编码要求
px[3] -= (px[3] - px[1]) % 2
if (px[2] - px[0]) < (u1 - u0) * ow - 1 and px[2] + 2 <= ow:
    px[2] += 2
px = tuple(px)
ch, cw = px[3] - px[1], px[2] - px[0]
print(f"旧俯视 {ow}x{oh} -> 裁 {px} -> 新俯视 {cw}x{ch}")

features = {k: dict(v) for k, v in src.features.items()
            if k.startswith("observation.") or k == "action"}
features[a.key] = {**features[a.key], "shape": (ch, cw, 3)}
dst_root = base / a.dst
if (dst_root / "meta" / "info.json").exists():
    if a.episode is None:
        raise SystemExit(f"{dst_root} 已存在（逐条续写请用 --episode）")
    dst = LeRobotDataset.resume(repo_id=f"local/{a.dst}", root=dst_root, image_writer_threads=0)
    if dst.meta.total_episodes != a.episode:
        raise SystemExit(f"目标已有 {dst.meta.total_episodes} 条，下一条应是 ep{dst.meta.total_episodes}，不是 ep{a.episode}")
else:
    if dst_root.exists():
        raise SystemExit(f"{dst_root} 存在但不完整，先删掉")
    if a.episode not in (None, 0):
        raise SystemExit("新建目标必须从 --episode 0 开始")
    dst = LeRobotDataset.create(repo_id=f"local/{a.dst}", fps=src.fps, features=features, root=dst_root,
                                robot_type=src.meta.robot_type, use_videos=True,
                                image_writer_threads=0)   # 同步写：解码比写盘快，异步队列会把内存撑爆

epi = np.asarray(src.hf_dataset["episode_index"])
todo = [a.episode] if a.episode is not None else range(src.meta.total_episodes)
for e in todo:
    for i in np.where(epi == e)[0]:
        item = src[int(i)]
        frame = {"task": item["task"]}
        for k in features:
            v = item[k]
            if k in src.meta.camera_keys:
                img = (v.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                if k == a.key:
                    img = np.ascontiguousarray(img[px[1]:px[3], px[0]:px[2]])
                frame[k] = img
            else:
                frame[k] = v.numpy().astype(np.float32)
        dst.add_frame(frame)
    dst.save_episode(parallel_encoding=False)
    print(f"ep{e} 完成")
dst.finalize()
if a.episode is not None and a.episode != src.meta.total_episodes - 1:
    print(f"ep{a.episode} 写入（共 {dst.meta.total_episodes} 条），继续下一条")
    raise SystemExit(0)

cap = dict(src_cap)
cap.update(overhead_roi=[round(v, 3) for v in new],
           shapes={**src_cap["shapes"], a.key.split(".")[-1]: [ch, cw]},
           derived_from=f"{a.src}（俯视从 {old} 重裁到 {new}）")
(dst_root / "arm_capture.json").write_text(json.dumps(cap, ensure_ascii=False, indent=2), encoding="utf-8")
print("完成 ->", dst_root, f"{dst.meta.total_episodes} 条 / {dst.meta.total_frames} 帧")
