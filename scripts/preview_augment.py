"""预览训练增强：从数据集里取几帧，每帧画 原图 + N 张随机增强，腕部和俯视各一行。

    python E:\\arm\\scripts\\preview_augment.py grasp_cyl_clean
    python E:\\arm\\scripts\\preview_augment.py grasp_cyl_clean --preset E:\\arm\\configs\\augment_preset.json --n 7
输出：<数据集>\\augment_preview.jpg。觉得太狠/太弱就改 configs\\augment_preset.json 里的 kwargs 再跑。
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.transforms import ImageTransforms, ImageTransformsConfig
from lerobot.transforms.transforms import ImageTransformConfig

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--preset", default=r"E:\arm\configs\augment_preset.json")
ap.add_argument("--n", type=int, default=7)
ap.add_argument("--frames", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

p = json.loads(Path(a.preset).read_text(encoding="utf-8"))
cfg = ImageTransformsConfig(enable=True, max_num_transforms=p["max_num_transforms"], random_order=p["random_order"],
                            tfs={k: ImageTransformConfig(**v) for k, v in p["tfs"].items()})
tf = ImageTransforms(cfg)
gen = torch.Generator().manual_seed(a.seed)

root = Path(r"E:\arm\datasets") / a.name
ds = LeRobotDataset(f"local/{a.name}", root=root)
rng = np.random.default_rng(a.seed)
picks = sorted(rng.choice(len(ds), size=a.frames, replace=False))
W = 220


def tile(t: torch.Tensor, label: str) -> np.ndarray:
    img = (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (W, int(W * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.putText(img, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    return img


rows = []
for i in picks:
    item = ds[int(i)]
    for key in ds.meta.camera_keys:
        x = item[key]
        cells = [tile(x, f"#{i} {key.split('.')[-1]} orig")]
        for j in range(a.n):
            cells.append(tile(tf(x, generator=gen), f"aug {j + 1}"))
        rows.append(np.hstack(cells))
h = max(r.shape[0] for r in rows)
w = max(r.shape[1] for r in rows)
rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
out = root / "augment_preview.jpg"
cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("preview ->", out, f"（{len(picks)} 帧 × {len(ds.meta.camera_keys)} 相机 × {a.n} 种随机增强）")
