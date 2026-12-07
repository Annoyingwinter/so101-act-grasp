@echo off
chcp 65001 >nul
rem 抓取 Skill 入口：固定接口 + 自动判定抓起 + 结构化 JSON 结果（可被上层规划器调用，也可批量自测）
rem 先关掉 LeLab / arm_console / teleop.bat；人站在臂旁，Ctrl+C 先原地冻结再安全收臂。
rem
rem 用法示例：
rem   grasp_skill.bat E:\arm\weights\act_v1_grasp_cube --timeout 15
rem   grasp_skill.bat E:\arm\weights\act_v1_grasp_cube --attempts 5 --record --json-out E:\arm\outputs\eval\skill_run.json
rem   grasp_skill.bat E:\arm\weights\smolvla_v1 --task "pick up the cube" --attempts 10 --record
rem   也可以直接把模型文件夹拖到本 bat 图标上！
rem 退出码：0=至少一次检测到稳定夹持，1=全部失败，2=装配/参数错误
set "PYTHONPATH=C:\Users\Public\opencv_msmf"
set "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0"
set "LELAB_WINDOWS_CAMERA_BACKEND=MSMF"

if "%~1"=="" (
  echo 用法：grasp_skill.bat ^<模型目录^> [可选参数...]
  echo 示例：grasp_skill.bat E:\arm\weights\act_v1_grasp_cube --attempts 5 --record --timeout 15
  echo 提示：也可把模型文件夹直接拖到 grasp_skill.bat 图标上启动。
  pause
  exit /b 1
)

C:\Users\Flexing\miniconda3\envs\lerobot\python.exe -I E:\arm\tools\grasp_skill.py %*
pause