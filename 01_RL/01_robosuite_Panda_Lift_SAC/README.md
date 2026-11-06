# Panda Lift · SAC

使用低维仿真状态训练 Panda 抓取并抬起方块。任务基于 robosuite，SAC 使用 Stable-Baselines3，动作通过 OSC_POSE 控制器执行。

## 能力与状态

- 60 维状态输入，7 维末端位姿增量和夹爪动作。
- 20 Hz 策略控制，支持完整训练、评估、回放和恢复。
- 配置、检查点、回报和成功指标按运行编号保存。
- 环境语义与端到端检查已通过；尚未完成正式基线训练。

## 结构

| 路径 | 内容 |
|---|---|
| scripts/lift_env.py | 观测、动作、超时和成功指标接口 |
| scripts/train.py | SAC 训练、定期评估和保存 |
| scripts/evaluate.py | 独立评估 |
| scripts/play.py | MuJoCo 策略回放 |
| scripts/common.py | 配置、路径和评估函数 |
| scripts/inspect_task.py | 原生任务核查 |
| configs/ | 基线与短程检查配置 |
| tests/ | 实际 MuJoCo 环境测试 |
| docs/ | 任务与接口定义 |
| results/ | 可复现的验证摘要 |

运行时创建 logs/RUN_ID、models/RUN_ID 和 results/RUN_ID。原始日志和模型不纳入 Git。

## 运行

安装依赖后，在仓库根目录执行：

```powershell
$rlPython = '.\.venv-robosuite\Scripts\python.exe'
$rlProject = '.\01_RL\01_robosuite_Panda_Lift_SAC'

& $rlPython -m unittest discover -s "$rlProject\tests" -v
& $rlPython -u "$rlProject\scripts\train.py" --config "$rlProject\configs\interface_check.json"
```

替换 RUN_ID 后评估与回放：

```powershell
$runId = 'RUN_ID'
$rlModel = "$rlProject\models\$runId\final_model.zip"
& $rlPython -u "$rlProject\scripts\evaluate.py" --model $rlModel --episodes 10
& $rlPython -u "$rlProject\scripts\play.py" --model $rlModel --episodes 3
```

evaluate.py 和 play.py 自动读取 logs/RUN_ID/config.json；如果模型位于项目运行目录外，用 --config 指定配置。

候选基线：

```powershell
& $rlPython -u "$rlProject\scripts\train.py" --config "$rlProject\configs\sac_baseline.json"
```

该配置预算为 100000 交互步、1000 步回合，尚未验证收敛。interface_check.json 仅运行 128 步、20 步回合，不能用于评价抓取能力。

恢复最后保存的策略及经验回放：

```powershell
& $rlPython -u "$rlProject\scripts\train.py" --resume $rlModel --steps 10000
```

--steps 表示追加步数。只支持 final_model.zip 和同目录 replay_buffer.pkl；恢复自动使用原配置，写入新 RUN_ID。定期检查点和 best_model 没有对应的经验回放快照，不用于恢复训练。

## 指标

- success_rate：回合内曾满足官方高度条件的比例。
- final_success_rate：回合结束时仍满足条件的比例。
- mean_max_success_streak_seconds：最长连续成功时长的均值。
- mean_return：回合累计奖励均值。

best_model 表示当前运行中的相对最好检查点，不保证任务已学会。

## 文档

- [任务定义](docs/01_Lift任务定义.md)
- [接口与实验输出](docs/02_训练与评估接口.md)
- [验证摘要](results/validation_summary.json)
