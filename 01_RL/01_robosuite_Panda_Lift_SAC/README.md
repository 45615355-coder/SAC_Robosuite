# Panda Lift · SAC

使用低维仿真状态训练 Panda 抓取并抬起方块。任务基于 robosuite，SAC 使用 Stable-Baselines3，动作通过 OSC_POSE 控制器执行。

[仓库首页](../../README.md) / [RL 实验](../README.md) / **Panda Lift**

[能力与结果](#能力与状态) · [文件结构](#结构) · [运行](#运行) · [Warp 测速](#panda-lift-物理步进测速) · [训练稳定性](#训练稳定性) · [指标](#指标)

## 能力与状态

| 项目 | 当前实现 |
|---|---|
| 观测 / 动作 | 60 维仿真状态；6 维末端位姿增量 + 1 维夹爪动作 |
| 控制 / 回合 | 20 Hz；正式任务最多 1000 步，成功后继续统计保持情况 |
| 工作流 | SAC 训练、定期评估、回放、final 与匹配经验池恢复 |
| 计算路径 | 标准 CPU MuJoCo + CPU/CUDA SAC；另有 Warp 批量实验路径 |
| 产物管理 | 按 RUN_ID 保存配置、检查点、指标、日志和末尾经验池 |
| 当前限制 | 百万步运行出现后期退化，最好模型的独立场景表现仍有限 |

### 策略表现

| 评估集合 | 590k：曾成功 / 结束成功 | 1000k final：曾成功 / 结束成功 |
|---|---|---|
| 固定 5 个开发场景 | 4/5 / 4/5 | 0/5 / 0/5 |
| 同组 20 个新场景 | 10/20 / 7/20 | 2/20 / 0/20 |

20 场景平均回报分别为 518.28 与 144.79；固定 5 场景为 863.96 与 190.62。**训练结束点并不等于最佳模型，当前未证明稳定收敛。** 原生成功只检查高度，不能单独证明持续夹持或动作平滑。[20 场景证据](results/checkpoint_comparison_20seeds.json)

单独的 seed=10043 接触诊断中，590k 有 963/1000 步同时满足抬升与双侧指垫接触，连续成功 48.15 秒。支持该场景持续夹持，但动作仍有明显手腕重定向；当前奖励未限定目标姿态、抬升位置或平滑度。[接触诊断](results/best_model_grasp_check.json)

### 工程与迁移验证

| 验证内容 | 已有证据与限制 |
|---|---|
| Windows / Ubuntu 环境 | 依赖、当时的 6 项测试、模型/经验池加载、离屏与窗口检查；Windows/Linux 环境分别创建 |
| Ubuntu 固定场景 | seed=10043 回报 973.7031342528215，结束成功；仅作迁移对照，不是新场景泛化 |
| 本机独立评估测速 | 相同 5 场景串行 33.63 秒、4 进程 17.20 秒，指标一致；正式评估入口仍顺序运行 |
| AutoDL | CUDA、NVIDIA EGL、短程更新/重载与百万步实验；实际跨平台续训仍待验证 |
| Warp | 物理、OSC 短轨迹与 CUDA Graph 吞吐已有实测；长期任务表现需另验 |

[Ubuntu 验收](../platform_checks/results/environment_ubuntu_cpu_result.json) · [AutoDL 验收](../platform_checks/results/environment_autodl_gpu_result.json) · [多环境训练结果](#多环境训练与复评)

## 结构

- [文件说明](文件说明.md)：各文件夹与主要文件用途。
- [程序说明](scripts/文件说明.md)：本项目所有程序的职责和输出。
- [使用说明](使用说明.md)：完整命令、参数含义，以及省略参数时实际执行的内容。
- [训练调试教程](docs/02_训练与评估接口.md#lift-训练调试教程) 讲解设备分工、采样环境数、经验池容量及如何做对照实验。

| 路径 | 内容 |
|---|---|
| scripts/lift_env.py | 观测、动作、超时和成功指标接口 |
| scripts/train.py | SAC 训练、定期评估和保存 |
| scripts/evaluate.py | 独立评估 |
| scripts/play.py | MuJoCo 策略回放 |
| scripts/common.py | 配置、路径和评估函数 |
| scripts/inspect_task.py | 原生任务核查 |
| configs/ | 候选基线、CPU/GPU 接口检查和经验池容量对照配置 |
| tests/ | 实际 MuJoCo 环境测试 |
| docs/ | 任务与接口定义 |
| results/ | 可复现的验证摘要 |

运行时创建 logs/RUN_ID、models/RUN_ID 和 results/RUN_ID。原始日志和模型不纳入 Git。

## 运行

安装依赖后，在仓库根目录执行。迁移环境应在新位置重新创建，方法见 [使用说明第 0 节](使用说明.md#0-局部环境重建与迁移)。Windows 与 Ubuntu 使用独立环境；以下是 PowerShell 命令，Linux 用户使用 [Ubuntu Bash 命令](使用说明.md#ubuntu-bash-命令)，先运行 `source 01_RL/platform_checks/ubuntu_env.sh`。

以下训练命令按需由使用者手动执行：

先按正式任务配置跑 15000 步时，请使用 [使用说明第 2 节](使用说明.md#2-按正式任务配置试跑-15000-步) 中的命令。下面保留的是快速接口检查入口，不是正式任务试跑。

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

`interface_check_gpu.json` 保持接口检查的 128 步预算、20 步回合和小型网络，仅改用途说明与 `device=cuda`，供已配置 GPU PyTorch 的环境手动验证策略更新。AutoDL 已完成 128 步、96 次 CUDA 更新，参数改变且有限，模型与 128 条经验重载通过；不代表抓取或加速结论。命令和默认行为见 [使用说明](使用说明.md#128-步-gpu-流程检查)。

经验池对照使用 `replay_buffer_200k_gpu.json` 和 `replay_buffer_1m_gpu.json`。两组均用 CUDA、种子 42，从零训练 100 万交互步，配置仅在 `sac.buffer_size` 上不同。AutoDL 上顺序运行，模型、经验池、指标和终端输出均落数据盘。运行方法见 [经验池容量对照](使用说明.md#经验池容量对照)。正式结果待记录。

`replay_buffer_200k_cpu.json` 仅将 20 万条 CUDA 配置的设备改为 CPU。用同一实例、相同步数区间和评估时点比较设备的实际运行速度。命令见 [CPU 运行](使用说明.md#20-万条经验池的-cpu-运行)。

`replay_buffer_1m_gpu_4env.json` 使用四个独立的 CPU 仿真子进程，合计训练 100 万步，共用 100 万条容量的经验池。前 1 万条为随机探索。此后每批收集 4 条经验，CUDA 执行 4 次梯度更新。训练评估仍沿用 5 个固定场景。见 [4 环境并行采样](使用说明.md#4-环境并行采样)。旧配置省略 `n_envs` 时使用单环境。

`replay_buffer_500k_gpu_8env.json` 用八个采样进程、50 万条经验池和 100 万步预算创建新策略，每批执行 8 次梯度更新。该配置用于探索运行吞吐与策略表现。与四环境配置比较时，经验池容量和采样调度都发生变化。见 [8 环境采样](使用说明.md#8-环境采样与-50-万条经验池)。

`replay_buffer_1m_cpu_8env.json` 从零运行 100 万个合计交互步，8 个子进程共用容量为 100 万条的经验池。随机探索结束后每采 8 条做 8 次梯度更新，采样、更新和评估均用 CPU。见 [8 环境纯 CPU 运行](使用说明.md#8-环境纯-cpu-与-100-万条经验池)。

`replay_buffer_200k_cpu_16env.json` 使用 16 个采样子进程，从零训练合计 100 万步，共用 20 万条容量的经验池。预热后每采 16 条执行 16 次 CPU 梯度更新。见 [16 环境纯 CPU 运行](使用说明.md#16-环境纯-cpu-与-20-万条经验池)。

20 万条经验池的同机测速从 `progress.csv` 取 2 万到 3 万训练步的累计耗时差，包含 3 万步定期评估和保存。AutoDL 上 CPU 用时 228 秒（43.86 步/秒），RTX 4090 CUDA 用时 291 秒（34.36 步/秒）。历史笔记本 Windows CPU 续训在同区间用时 220 秒（45.45 步/秒）。以上仅覆盖该计时窗口。见 [环境验收摘要](../platform_checks/results/environment_autodl_gpu_result.json)。

### Panda Lift 物理步进测速

`benchmark_mjwarp_physics.py` 从项目的 Panda Lift 环境取得场景、初始状态和固定执行器控制量，对照原生 MuJoCo 单环境与 Warp GPU 批量步进。计时排除预热、数据传输和 CUDA Graph 构建，并输出末态差异。[测速命令与参数](使用说明.md#panda-lift-物理步进测速)

AutoDL RTX 3080 Ti 的单次实测使用种子 42，每个环境推进 250 个物理子步。GPU 批次中的环境均从同一状态出发。

| 后端 | 环境数 | 合计物理子步/秒 | 相对单环境 CPU 吞吐 |
|---|---:|---:|---:|
| MuJoCo CPU | 1 | 20,213 | 1.00 倍 |
| Warp GPU | 1 | 1,482 | 0.07 倍 |
| Warp GPU | 16 | 25,189 | 1.25 倍 |
| Warp GPU | 64 | 92,352 | 4.57 倍 |
| Warp GPU | 128 | 177,966 | 8.80 倍 |

128 环境组的末步接触条目合计为 512，位置和速度向量相对 CPU 末态的最大分量差分别为 `4.86e-7` 和 `1.04e-5`。计时仅覆盖固定控制量的物理求解。多样化初始状态、闭环抓取和训练吞吐需另行验证。[实测数据](../platform_checks/results/environment_autodl_gpu_result.json)

`check_mjwarp_osc.py` 对照 robosuite 原生控制器与批量 Torch OSC，保留各环境的方块尺寸、质量及派生惯量参数。RTX 3080 Ti 的 16 环境短程闭环通过，25 个子步内最大速度分量差为 `2.82295e-6 rad/s`，周期末 `qpos` 最大分量差为 `9.04926e-7`。[闭环检查命令](使用说明.md#panda-lift-warp-闭环检查)

`physics_backend=warp` 通过 SB3 VecEnv 接入 GPU 物理、控制器、观测和奖励，SAC 更新使用 CUDA。回合初始化调用 robosuite 原生重置，经验池和 VecEnv 边界使用 NumPy，定期评估用原生 CPU MuJoCo。RTX 3080 Ti 的 4 步回合试跑完成了 160 个交互步和 144 次更新，并保存最终模型。[训练命令与配置](使用说明.md#16-环境-warp-与-cuda-sac)

RTX 3080 Ti 上两次训练都使用 16 个 Warp 环境、20 万条经验池和 CUDA SAC，以 2 万到 3 万步的检查点间隔计时，含 5 轮定期评估和检查点保存。逐次提交耗时 406.8 秒（**24.58 步/秒**），CUDA Graph 耗时 274.7 秒（**36.40 步/秒**），吞吐提高约 48%。两次日志分别记录了 67.6 秒和 65.7 秒的评估回合用时。扣除这些回合用时后，速度分别为 29.48 和 47.85 步/秒，余下时间仍包含回合重置和检查点保存。CUDA Graph 速度试跑完成了 3 万个交互步和 2 万次更新，最终模型已保存。

RTX 4090 实例用相同的 CUDA Graph 配置复测，2 万到 3 万步耗时 150.2 秒（**66.58 步/秒**）。5 轮评估回合共用时 44.6 秒，扣除这些回合用时后约为 94.70 步/秒。跨实例的速度差反映整套训练配置的吞吐。4090 试跑完成 3 万步和 2 万次 SAC 更新，末次评估平均回报 77.324，5 回合均未达到成功条件。[实测数据](../platform_checks/results/environment_autodl_gpu_result.json)

在同一 RTX 4090 实例改为每批采 4 条、更新 4 次，从零训练 3 万步。2 万到 3 万步耗时 272.7 秒（**36.68 步/秒**），总吞吐较 16 环境低约 45%。5 轮评估回合共用时 50.1 秒，扣除后约为 44.92 步/秒。两组均完成 2 万次更新，3 万步末次评估均为 0/5 成功。本次同机对照测量短程吞吐，长期抓取表现待测。[实测数据](../platform_checks/results/environment_autodl_gpu_result.json)

从 3 万步检查点开启独立短程对照，两个模式各预热并测量 512 步。CUDA Graph 通过两轮短回合的观测、奖励与重置核对。对照的观测最大分量差为 `7.53403e-05`，奖励最大差为 `2.70084e-08`。

| RTX 3080 Ti 模式 | 端到端速度（步/秒） | 采样耗时 | 两段 Warp 步进流计时 | SAC 更新耗时 |
|---|---:|---:|---:|---:|
| 逐次提交 | 27.22 | 10.75 秒 | 8.18 秒 | 8.00 秒 |
| CUDA Graph | 46.84 | 3.12 秒 | 1.04 秒 | 7.75 秒 |

此次短程对照采用新经验池，CUDA Graph 吞吐为逐次提交的 1.721 倍，更新耗时约占总时长的 71%。该计时覆盖采样和更新，评估与保存开销见上面的训练窗口。[实测数据](../platform_checks/results/environment_autodl_gpu_result.json) · [Warp 性能诊断](使用说明.md#warp-性能诊断)

### 多环境训练与复评

三组使用相同的任务设置和训练种子 42，各完成 100 万步及 99 万次梯度更新。平均速度按运行摘要计算，包含评估和保存。复评在本机 Ubuntu 以 CPU 推理，对每组的最佳模型和最终模型分别使用相同的 5 个新种子（20142–20146）。

| 配置 | 实测训练速度（步/秒） | 最佳检查点步数 | 最佳模型曾抬起 / 结束成功 | 最终模型曾抬起 / 结束成功 |
|---|---:|---:|---|---|
| 20 万池 / 16 环境 CPU | 57.98 | 910000 | 2/5，1/5 | 4/5，1/5 |
| 50 万池 / 8 环境 CUDA | 33.81 | 150000 | 1/5，0/5 | 0/5，0/5 |
| 100 万池 / 4 环境 CUDA | 30.22 | 350000 | 3/5，0/5 | 0/5，0/5 |

16 环境 CPU 最终模型在 seed=20142 保持成功至结束，最长连续成功 40.65 秒。最佳模型在 seed=20143 保持成功至结束，最长连续成功 46.35 秒。三组的设备、采样环境数、经验池容量和并发负载不同。结果记录各配置的表现，因果对照需要固定其余变量并使用多个训练种子。

16 环境 CPU 的 100 万步定期检查点在原评估种子 10042 上，云端最长连续成功 46.65 秒并保持到结束，本机复评最长连续成功 9.65 秒并在结束前掉落。该场景的跨机器轨迹存在差异。

### 训练稳定性

单环境及 8 环境 CUDA 运行出现 Critic 损失增长。8 环境组在经验池填满前已经出现异常，4 环境 CUDA 组后期损失回落但独立评估未恢复抓取。各组最终经验池的离线抽样支持继续排查价值学习及输入尺度，具体调参效果尚待验证。 [训练稳定性诊断](docs/02_训练与评估接口.md#训练稳定性诊断)

恢复最后保存的策略及经验回放：

```powershell
& $rlPython -u "$rlProject\scripts\train.py" --resume $rlModel --steps 10000
```

--steps 表示追加步数。只支持 final_model.zip 和同目录 replay_buffer.pkl；恢复自动使用原配置，写入新 RUN_ID。定期检查点和 best_model 没有对应的经验回放快照，不用于恢复训练。

## 指标

启动时会先做独立评估，因此累计训练步数可能暂时保持 0。评估开始会提示“正在评估”，每轮完成后显示“已评估 i/n”及本轮实际步数。入口隐藏 robosuite 的重复 INFO 与 SB3 终端大表格，警告和错误仍显示，详细指标继续写入 CSV。详细说明见 [使用说明](使用说明.md)。

- success_rate：回合内曾满足官方高度条件的比例。
- final_success_rate：回合结束时仍满足条件的比例。
- mean_max_success_streak_seconds：最长连续成功时长的均值。
- mean_return：回合累计奖励均值。

best_model 表示当前运行中的相对最好检查点，不保证任务已学会。

固定场景的最好检查点与最终检查点表现差异明显，回放和评估时应明确选择模型；`final_model.zip` 不代表整次训练的最优策略。当前完整结果见 [策略实测表现](docs/02_训练与评估接口.md#当前策略实测表现)。

## 文档

- [任务定义](docs/01_Lift任务定义.md)
- [接口与实验输出](docs/02_训练与评估接口.md)
- [验证摘要](results/validation_summary.json)
