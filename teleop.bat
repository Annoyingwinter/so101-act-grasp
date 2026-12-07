@echo off
rem SO101 演示遥操作（tools\teleop_demo.py）：自动认主臂/从臂串口，从臂慢速对齐后再跟随，开力矩超时自动重试，
rem Ctrl+C 先把从臂慢慢收到休息位再断力矩（再按一次 Ctrl+C 立刻断）。原版命令在 teleop_orig.bat。
rem LeLab / 控制台开着时串口被占，先关掉。
C:\Users\Flexing\miniconda3\envs\lerobot\python.exe -I E:\arm\tools\teleop_demo.py %*
pause
