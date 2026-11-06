# SAC_Robosuite

基于 **MuJoCo、robosuite 和 Stable-Baselines3** 的强化学习实践项目，包含 Panda Lift 的 SAC 训练、独立评估、策略回放和恢复训练，以及强化学习基础练习。

## 功能

- Panda 机械臂抓取与抬升任务，使用低维仿真状态输入。
- 60 维观测、7 维末端运动与夹爪动作，20 Hz 策略控制。
- SAC 训练、定期评估、检查点保存与经验回放恢复。
- 回报、任务成功率、最终成功率和连续成功时间统计。
- 原生 Windows 环境适配、随机种子复现与环境接口测试。

训练框架已通过端到端检查。**当前仅完成短程流程验证，尚未得到学会抓取的策略，也未验证正式基线收敛。**

## 目录

```text
SAC_Robosuite/
├── 01_RL/
│   ├── 01_robosuite_Panda_Lift_SAC/   # 机械臂 SAC 实验
│   │   ├── configs/                  # 基线与接口检查配置
│   │   ├── scripts/                  # 环境、训练、评估和回放
│   │   ├── tests/                    # 环境语义测试
│   │   ├── docs/                     # 任务定义与接口说明
│   │   └── results/                  # 接口快照与验证摘要
│   ├── RL_course_learning/           # 强化学习基础练习
│   └── platform_checks/              # Windows 平台检查
├── requirements.txt
└── THIRD_PARTY_NOTICES.md
```

## Windows 安装

已验证 Python 3.11。虚拟环境保存在仓库内，不修改全局 Python。

```powershell
git clone https://github.com/45615355-coder/SAC_Robosuite.git
cd SAC_Robosuite
py -3.11 -m venv .venv-robosuite
& '.\.venv-robosuite\Scripts\python.exe' -m pip install -r requirements.txt
```

依赖版本以 requirements.txt 为准；完整 Windows 环境快照见 [requirements-windows.txt](01_RL/platform_checks/requirements-windows.txt)。当前测试使用 CPU 版 PyTorch。GPU 配置和其他操作系统尚未验证。robosuite 官方主要支持 Linux/macOS，Windows 可运行但需关注版本和渲染兼容性。

## 快速运行

在仓库根目录执行：

```powershell
$rlPython = '.\.venv-robosuite\Scripts\python.exe'
$rlProject = '.\01_RL\01_robosuite_Panda_Lift_SAC'

# 环境接口测试
& $rlPython -m unittest discover -s "$rlProject\tests" -v

# 128 步端到端检查，验证完整流程
& $rlPython -u "$rlProject\scripts\train.py" --config "$rlProject\configs\interface_check.json"
```

训练入口打印 RUN_ID，并在 logs、models、results 中建立同名目录。将下方 RUN_ID 替换为本次输出：

```powershell
$runId = 'RUN_ID'
$rlModel = "$rlProject\models\$runId\final_model.zip"
& $rlPython -u "$rlProject\scripts\evaluate.py" --model $rlModel --episodes 10
& $rlPython -u "$rlProject\scripts\play.py" --model $rlModel --episodes 3
```

128 步配置仅用于接口检查，不能据此评价抓取能力。正式候选配置使用 1000 步回合和 100000 步初始预算，尚未验证收敛：

```powershell
& $rlPython -u "$rlProject\scripts\train.py" --config "$rlProject\configs\sac_baseline.json"
```

完整运行方法见 [Panda Lift 项目说明](01_RL/01_robosuite_Panda_Lift_SAC/README.md)。

## 实验定义

策略直接读取仿真中的物体与机器人状态，不使用相机识别。SAC 输出运动意图，robosuite 的 OSC_POSE 控制器负责力矩执行。

官方成功判据是方块中心高于桌面 4 cm，不要求持续夹持；项目同时记录结束成功率和最长连续成功时长。超时按截断处理，避免将时间上限误当作自然终止。

- [任务与奖励定义](01_RL/01_robosuite_Panda_Lift_SAC/docs/01_Lift任务定义.md)
- [训练、评估与恢复接口](01_RL/01_robosuite_Panda_Lift_SAC/docs/02_训练与评估接口.md)
- [验证摘要](01_RL/01_robosuite_Panda_Lift_SAC/results/validation_summary.json)

## 依赖与来源

- [robosuite](https://github.com/ARISE-Initiative/robosuite)：机器人任务、模型和控制器。
- [MuJoCo](https://github.com/google-deepmind/mujoco)：动力学与接触仿真。
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)：SAC 实现。

这是基于成熟框架组织的任务实验，不宣称从零实现 SAC 或严格复现 robosuite 历史论文基准。模型、经验回放、原始日志、虚拟环境及课程教材不纳入 Git；实验在本地生成输出。第三方许可见 [来源说明](THIRD_PARTY_NOTICES.md)。
