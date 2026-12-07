# -*- coding: utf-8 -*-
r"""一次性检查这台机器上的所有相机：逐个索引抓帧、报参数、存图。

用法（必须带 MSMF 版 OpenCV 和 HW transform 开关）：

    $env:PYTHONPATH="C:\Users\Public\opencv_msmf"
    C:\Users\Flexing\miniconda3\envs\lerobot\python.exe E:\arm\scripts\cameras_check.py
    # 只看某一台： --index 1
    # 指定分辨率： --width 1920 --height 1080

实测索引（2026-11-17，三台相机同时插着）：
    0 = 腕部相机 "USB Camera" (VID_0C45&PID_636B)
    1 = 上方俯视 "2MP USB Camera" (VID_2BDF&PID_02B2)
    2 = 笔记本内置 "HD Webcam" (VID_04F2&PID_B7DD)
索引会随插拔顺序变，别写死，先跑这个脚本看内容。
"""
import os
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import argparse, time
from pathlib import Path

import cv2
import numpy as np

try:  # 压掉 MSMF 的刷屏 WARN（相机被占用时会刷几千行）
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=None, help="只开这一个索引；不填则 0..3 全扫")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--warmup", type=float, default=2.5, help="自动曝光收敛时间（秒），过曝时加大")
    ap.add_argument("--out", default=r"E:\arm\outputs\diagnostics\cameras")
    args = ap.parse_args()

    assert cv2.getBuildInformation().count("Media Foundation:            YES"), \
        "这份 cv2 没有 MSMF，检查 PYTHONPATH=C:\\Users\\Public\\opencv_msmf"

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    indices = [args.index] if args.index is not None else list(range(4))
    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
        if not cap.isOpened():
            print(f"[{idx}] 打不开（被别的进程占用，或没有这台设备）")
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

        t0 = time.time()
        while time.time() - t0 < args.warmup:
            cap.read()

        n, last = 0, None
        t0 = time.time()
        while time.time() - t0 < 1.0:
            ok, f = cap.read()
            if ok:
                n += 1
                last = f
        if last is None:
            print(f"[{idx}] 打开了但读不到帧")
            cap.release()
            continue

        g = cv2.cvtColor(last, cv2.COLOR_BGR2GRAY)
        path = outdir / f"camera_{idx}.jpg"
        cv2.imwrite(str(path), last)
        print(f"[{idx}] {last.shape[1]}x{last.shape[0]}  ~{n} fps  "
              f"mean={g.mean():.0f}  clip>=250={(g >= 250).mean() * 100:.1f}%  -> {path}")
        cap.release()


if __name__ == "__main__":
    main()
