@echo off
chcp 65001 >nul
rem 通用免重启连续评测入口（支持 ACT / Diffusion / SmolVLA / 任意 LeRobot 策略）
rem 先关掉 LeLab / arm_console / teleop.bat；人站在臂旁，随时可按空格提前结束本轮或 Ctrl+C 急停。
rem
rem 用法示例：
rem   eval_loop.bat E:\arm\weights\act_v1_grasp_cube
rem   eval_loop.bat E:\arm\weights\act_v1_grasp_cube --episodes 20 --spots 10 --duration 15
rem   eval_loop.bat E:\arm\weights\act_v1_grasp_cube -o n_action_steps=50
rem   eval_loop.bat E:\arm\weights\act_v1_grasp_cube --record --stop-on-grasp --auto-grade
rem     --record 逐帧关节+动作+双相机视频全量记录；--stop-on-grasp 判定抓起即停；--auto-grade 回车采纳自动打分
rem   也可以直接把模型文件夹拖到本 bat 图标上！
set "PYTHONPATH=C:\Users\Public\opencv_msmf"
set "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0"
set "LELAB_WINDOWS_CAMERA_BACKEND=MSMF"

if "%~1"=="" (
  echo 用法：eval_loop.bat ^<模型目录^> [可选参数...]
  echo 示例：eval_loop.bat E:\arm\weights\act_v1_grasp_cube --episodes 20 --spots 10 --duration 15
  echo 提示：也可把模型文件夹直接拖到 eval_loop.bat 图标上启动。
  pause
  exit /b 1
)

C:\Users\Flexing\miniconda3\envs\lerobot\python.exe -I E:\arm\tools\eval_loop.py %*
pause