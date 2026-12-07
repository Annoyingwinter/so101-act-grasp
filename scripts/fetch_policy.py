"""下载社区策略权重到 E:\\arm\\weights\\<名字>，并把 SmolVLA 骨干的配置/分词器（不含 2 GB 权重）放到旁边。

    python scripts\\fetch_policy.py Harrysunshine/so101-smolvla-sim-real-10task
    python scripts\\fetch_policy.py lerobot/smolvla_base

走本机代理（默认 http://127.0.0.1:7890，可用 --proxy 改，--proxy "" 不走代理）。
"""
import argparse
import json
import os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("repo_id")
ap.add_argument("--proxy", default="http://127.0.0.1:7890")
ap.add_argument("--root", default=r"E:\arm\weights")
args = ap.parse_args()
if args.proxy:
    os.environ["HTTPS_PROXY"] = os.environ["HTTP_PROXY"] = args.proxy

from huggingface_hub import snapshot_download  # noqa: E402  (代理环境变量要先设)

root = Path(args.root)
dst = root / args.repo_id.split("/")[-1]
p = snapshot_download(args.repo_id, local_dir=dst)
print("policy ->", p)

cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
vlm = cfg.get("vlm_model_name")
if vlm:
    vdst = root / vlm.split("/")[-1]
    snapshot_download(vlm, local_dir=vdst,
                      allow_patterns=["*.json", "*.txt", "tokenizer*", "*.jinja"])
    print("vlm config/tokenizer ->", vdst)
