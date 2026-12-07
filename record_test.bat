@echo off
rem SO101 dry-run record: 2 episodes, LOCAL only (no HF push, no login needed).
rem Setup before running: leader COM3 + follower COM7 plugged in,
rem external webcam (index 2) aimed at the arm workspace, red block + bowl placed.
rem Controls: right-arrow = start/finish episode, escape = stop & save.
C:\Users\Flexing\miniconda3\envs\lerobot\Scripts\lerobot-record.exe ^
  --robot.type so101_follower --robot.port COM7 --robot.id so101_follower ^
  --robot.cameras="{\"third_person\": {\"type\": \"opencv\", \"index_or_path\": 2, \"width\": 640, \"height\": 480, \"fps\": 30}}" ^
  --teleop.type so101_leader --teleop.port COM3 --teleop.id so101_leader ^
  --dataset.repo_id so101_dryrun/block_bowl ^
  --dataset.single_task "Pick the red block and drop it into the bowl" ^
  --dataset.num_episodes 2 ^
  --dataset.fps 30 ^
  --dataset.push_to_hub false ^
  --dataset.no_stamp true ^
  --display true
pause
