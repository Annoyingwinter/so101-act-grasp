"""离线检查一个训练好的策略：在本机 CPU 上加载，喂数据集里的真实帧，看推理耗时和预测动作与示教动作的差距。

不动机械臂，不开相机。用来在真臂测试前确认：权重能加载、相机名/图像尺寸对得上、推理够快、预测的动作像样。

    python E:\\arm\\scripts\\offline_eval_policy.py E:\\arm\\weights\\act_v1_grasp_cube\\pretrained_model grasp_cube_v1
    python ... --episodes 0,12,30,48 --stride 25

对每条抽样的条目，每隔 stride 帧取一帧，用策略预测一整段动作块（chunk），和数据集里之后真实的动作逐步比较：
  * 第 1 步误差：下一步就要执行的动作偏差（最关键）；
  * 整块平均误差：越往后越大是正常的（ACT 每块重新规划）。
误差单位：关节为度，夹爪为 0–100。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("policy_dir")
    ap.add_argument("dataset", help="E:\\arm\\datasets 下的清洗集名字")
    ap.add_argument("--episodes", default="", help="逗号分隔；默认均匀抽 5 条")
    ap.add_argument("--stride", type=int, default=30, help="每条每隔多少帧测一次")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU 线程数，0 = 默认")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    pdir = Path(args.policy_dir)
    cfg = PreTrainedConfig.from_pretrained(pdir)
    cfg.device = "cpu"
    t0 = time.perf_counter()
    policy = ACTPolicy.from_pretrained(pdir, config=cfg).to("cpu").eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=pdir, preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    print(f"加载 {time.perf_counter() - t0:.1f}s；输入 {list(cfg.input_features)}；chunk {cfg.chunk_size}，"
          f"每块执行 {cfg.n_action_steps} 步")

    ds = LeRobotDataset(f"local/{args.dataset}", root=Path(r"E:\arm\datasets") / args.dataset)
    missing = [k for k in cfg.input_features if k not in ds.features]
    if missing:
        print(f"数据集缺少策略要的输入 {missing}")
        return 1
    for k, f in cfg.input_features.items():
        if f.type.name == "VISUAL":
            ds_shape = tuple(ds.features[k]["shape"])
            print(f"  {k}: 策略 {tuple(f.shape)}  数据集 {ds_shape}")

    ep_idx = np.asarray(ds.hf_dataset["episode_index"])
    n_ep = int(ep_idx.max()) + 1
    eps = [int(e) for e in args.episodes.split(",") if e] or sorted({0, n_ep // 4, n_ep // 2, 3 * n_ep // 4, n_ep - 1})
    actions = np.stack([np.asarray(a) for a in ds.hf_dataset["action"]]).astype(np.float32)

    first, chunk_err, times = [], [], []
    for e in eps:
        idx = np.where(ep_idx == e)[0]
        for j in range(0, len(idx) - 1, args.stride):
            i = int(idx[j])
            item = ds[i]
            batch = {k: item[k].unsqueeze(0) for k in cfg.input_features}
            batch["task"] = [item["task"]]
            with torch.inference_mode():
                t = time.perf_counter()
                b = pre(batch)
                chunk = policy.predict_action_chunk(b)          # (1, chunk, 6)，归一化空间
                chunk = post(chunk)                              # 反归一化 -> 度 / 夹爪
                times.append(time.perf_counter() - t)
            pred = chunk[0].cpu().numpy()
            n = min(len(pred), len(idx) - j)
            gt = actions[idx[j:j + n]]
            err = np.abs(pred[:n] - gt)
            first.append(err[0])
            chunk_err.append(err.mean(0))
        print(f"  ep{e}: {len(range(0, len(idx) - 1, args.stride))} 个测点")

    first, chunk_err, times = np.array(first), np.array(chunk_err), np.array(times[1:] or times)
    print(f"\n推理一块（预处理+模型+后处理，CPU）：中位 {np.median(times) * 1000:.0f} ms，最慢 {times.max() * 1000:.0f} ms")
    print(f"  每块执行 {cfg.n_action_steps} 步 @30fps = {cfg.n_action_steps / 30:.1f}s 才需要重新推理一次")
    print(f"\n{'关节':14s} {'第1步误差':>10s} {'整块平均':>10s}")
    for k, j in enumerate(JOINTS):
        print(f"{j:14s} {first[:, k].mean():10.2f} {chunk_err[:, k].mean():10.2f}")
    print(f"{'全部':14s} {first.mean():10.2f} {chunk_err.mean():10.2f}   （{len(first)} 个测点）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
