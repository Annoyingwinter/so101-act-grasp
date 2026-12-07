# 08 评测全量记录与抓取 Skill

`tools/eval_loop.py` 新增三块能力：**全量数据记录**、**抓取自动判定**、**Skill 封装**（`tools/grasp_skill.py`）。
安全闭环（预对齐防猛甩、25°/s 回起点、每帧限幅、急停冻结、收臂断力矩）与原来完全一致。

## 1. 全量记录 `--record`

复用 LeRobot 官方 Sentry 录制管线（与 LeLab 录制同 schema），**每轮 = 一个 episode**：

- 逐帧 6 关节实际位置（`observation.state`）+ 策略下发动作（`action`），float32 parquet；
- 每路相机逐帧 mp4（流式编码，不拖控制节拍）；
- 任务词、时间戳、episode 索引齐全，可直接用 `LeRobotDataset` 读取、回放、筛进训练集。

数据落盘布局（默认根目录 `E:\arm\outputs\eval\records\`）：

```
rollout_eval_<模型名>_<会话时间戳>\        ← LeRobotDataset（data\*.parquet + videos\*.mp4 + meta\）
rollout_eval_<模型名>_<会话时间戳>.labels.jsonl   ← 每轮标签：trial/spot/task/duration/early_stop/
                                                  auto_grasp/gripper_end/episode_index/grasped/success/
                                                  reason/disposition(save|discard|quit|interrupted|estop_*)
rollout_eval_<模型名>_<会话时间戳>.meta.json      ← 模型信息、home 位形、判定阈值、相机规划
```

`results.csv` 新增三列（旧文件自动迁移补齐）：`auto_grasp`、`episode_index`、`record_repo`，
用 `episode_index + record_repo` 就能从打分表跳到对应轨迹和视频。

```bat
eval_loop.bat E:\arm\weights\act_v1_grasp_cube --episodes 20 --spots 10 --duration 15 --record
```

## 2. 抓取自动判定 `--stop-on-grasp` / `--auto-grade`

启发式（夹爪 0–100 量程）：**先张开 ≥33 → 收拢进夹持带 [15,70] → 带内稳定保持 1s（波动 ≤2）** 判为"已夹持"。
全闭（<15）视为夹空/压顶，从未张开不判（排除起点半闭误判）。阈值已用首批真机数据校准（见 §6）。

- `--stop-on-grasp`：判定抓起立即结束本轮（`early_stop=auto_grasp`），省时间；**仅适合纯抓取任务，抓放任务勿用**（会掐断放置阶段）；
- `--auto-grade`：打分提示符直接回车 = 采纳自动判定（夹持→2 仅抓起，否则→3 失败）；
- 阈值可调：`--grasp-open-min 33 --grasp-hold-band 15,70 --grasp-hold-s 1.0 --grasp-stable-tol 2.0`。
- 判定器只采**本回合开始后**的观测（单调时钟门控），回起点阶段夹爪扫过张开带不会造成开局误报。

**校准建议**：先 `--record` 跑一批，对照 labels 里人工打分与 `auto_grasp` 是否一致，
用 parquet 里的夹爪轨迹微调夹持带（不同物体宽度对应不同夹持区间）。
自动判定只覆盖"夹住"，"放进黑环"这类任务级成功仍需人工确认或后续加视觉检测。

## 3. 抓取 Skill `tools/grasp_skill.py`

把抓取封装成 π0.5 式低层子任务技能：固定接口（模型 + 任务词 + 超时），返回结构化结果。

上层 import（模型常驻，连续调用零等待）：

```python
from grasp_skill import GraspSkill
skill = GraspSkill(r"E:\arm\weights\act_v1_grasp_cube", record=True)
r = skill.attempt(timeout_s=15)          # 可传 task="..." 换指令（SmolVLA）、spot=3 标记点位
# r: {skill, grasped, success, duration_s, early_stop(auto_grasp|timeout|estop),
#     gripper_end, episode_index, record_repo, ...}
skill.close()                            # 25°/s 收臂 + 断力矩；也支持 with GraspSkill(...) as skill:
```

CLI / 拖拽入口：

```bat
grasp_skill.bat E:\arm\weights\act_v1_grasp_cube --attempts 5 --record --json-out E:\arm\outputs\eval\skill_run.json
```

每次尝试输出一行 JSON，结束写汇总；退出码 0=至少一次夹持、1=全失败、2=装配错误。
Ctrl+C 不抛出：原地冻结，`attempt` 返回 `early_stop="estop"`，由上层决定后续。
当前 `success = grasped`（稳定夹持即成功）；接"放置"子任务后可扩展为任务级判定。

## 4. 失败分析 → 补数据 → 重训 工作流

1. `--record` 跑基线（每点位 ≥5 轮），坚持填失败原因（CSV `reason`）；
2. 筛 `labels.jsonl`：`disposition=save` 且 `success=0` → 拿 `episode_index` 回放 mp4 + 画关节轨迹，
   归类失败模式（接近偏了 / 闭合时机 / 夹持深度 / 点位超分布）；
3. 针对最大失败类别补录人工纠正演示（LeLab 录制，或官方 `lerobot-rollout --strategy.type=dagger`
   人在环纠正管线，引擎已内置），混入训练集重训；
4. 同协议复测对比成功率（同一批点位、同样轮数）。

注意：失败轨迹本身**不要**直接混进模仿学习训练集，只用于归因和定位补数据的位置。

## 5. 免硬件自检

```bat
C:\Users\Flexing\miniconda3\envs\lerobot\python.exe -I E:\arm\tools\selftest_eval.py
```

真实加载 ACT 权重 + 模拟从臂/相机，验证判定逻辑（含低张开/全闭/陈旧门控回归）、记录落盘、CSV/标签、Skill 全链路（36 项），
不占串口不开相机，产物在 `outputs\eval\selftest\<时间戳>\`。改完代码先跑它再上真机。

## 6. 首批评测结论与阈值校准（会话 20261128_233125，act_v1_grasp_cube）

7 轮有效：成功 3（43%）、抓起 5（71%）。逐帧 parquet + 腕部 mp4 + 标签齐全，抽帧图在
`outputs\eval\analysis\20261128_233125\ep{k}_sheet.jpg`（每轮 5 帧横条）。

**失败模式（视觉 + 轨迹坐实）：**

| 点位 | 结果 | 模式 | 证据 |
|---|---|---|---|
| 1 | 抓起未放进 | 放置精度差：抓运正常，释放落在环沿而非环心 | ep0 夹爪 39.7→16.8 夹住，lift 抬起，末帧方块压环边 |
| 4 | 没去抓 | 目标错位：夹爪在环附近空抓，方块始终在角落没动 | ep3 夹爪 43→14.8 全闭（夹空），视频方块未移位 |
| 5 | 压顶 | 接近角错误：爪子从上方压住方块而非侧向包络 | ep4 夹爪 41.5→14.1，视频爪子压在方块顶面、方块被推歪 |
| 2 | （流程伪影） | `--stop-on-grasp` 4.5s 掐断放置，非模型失败 | ep1 仅 4.1s，抓起抬起即被脚本结束 |

成功轮（3/6/7）：抓→抬→运→放环心→释放，干净完整。

**判定器校准（旧 45/[8,70] → 新 33/[15,70]）：**
- 策略接近时夹爪张开峰值仅 37–45（起点 23），旧 `open_min=45` 漏检 4/5 真实夹持 → 降到 33；
- 夹空/压顶全闭实测约 14，夹住方块约 17–21，旧 `band_lo=8` 从不拒绝 → 升到 15；
- 回起点陈旧观测门控修复 t7 首轮 0.94s 开局误报。
- 重分类与人工一致率 3/8 → 6/8。剩两处：t2 是被掐断的截断伪影（去掉 stop-on-grasp 即消失）；
  t4 慢收拢中途穿过夹持带停留 1s 触发启发式误报（已知局限）。**auto_grasp 仅作提示，人工打分为准。**

**下一批评测命令（抓放任务去掉 stop-on-grasp，时长加到 20s）：**

```bat
E:\arm\eval_loop.bat E:\arm\weights\act_v1_grasp_cube --episodes 20 --spots 10 --duration 20 --record
```

改进优先级：① 点位 4 目标错位（最严重，补该点位演示或查训练分布）；② 点位 5 接近角（补侧向包络演示）；
③ 点位 1 放置精度（补环心释放演示）。失败轨迹只归因，不直接混入训练集。