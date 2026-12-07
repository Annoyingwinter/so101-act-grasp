@echo off
rem SO-101 realtime arm console  ->  http://127.0.0.1:8765
rem 热改参数直接驱动从臂，不编译、不烧录。
rem 末端相机(0C45:636B)只能用 MSMF 版 OpenCV 打开；关闭其硬件色彩转换后打开约 0.3 s。
rem 俯视相机(2MP USB Camera, MSMF index 1)同时显示在页面下方；不需要就加 --overhead-camera -1。
set "PYTHONPATH=C:\Users\Public\opencv_msmf"
set "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0"
C:\Users\Flexing\miniconda3\envs\lerobot\python.exe E:\arm\scripts\arm_console.py --port COM7 --camera 0 --overhead-camera 1 --backend msmf --http-port 8765
pause
