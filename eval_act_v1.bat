@echo off
rem 真臂测试 v1 纯 ACT（grasp_cube_v1，50k 步）。先关掉 LeLab / 控制台 / teleop.bat；人在臂旁，随时 Ctrl+C。
rem 参数可追加，例如：eval_act_v1.bat --duration 40    或    eval_act_v1.bat --no-park
chcp 65001 >nul
C:\Users\Flexing\miniconda3\envs\lerobot\python.exe -I E:\arm\tools\eval_policy.py E:\arm\weights\act_v1_grasp_cube\pretrained_model %*
pause
