# SAC_Robosuite

基于 **MuJoCo、robosuite 和 Stable-Baselines3** 的强化学习实践项目，包含 Panda Lift 的 SAC 训练、独立评估、策略回放和恢复训练，以及Panda Wipe单目视觉/力反馈SAC与强化学习基础练习。

想了解如何从单环境 CPU 基线走到多环境、CUDA 及 Warp，以及如何选择经验池和更新频率，可从 [Lift 训练调试教程](01_RL/01_robosuite_Panda_Lift_SAC/docs/02_训练与评估接口.md#lift-训练调试教程) 开始。

## 功能

- Panda 机械臂抓取与抬升任务，使用低维仿真状态输入。
- 60 维观测、7 维末端运动与夹爪动作，20 Hz 策略控制。
- SAC 训练、定期评估、检查点保存与经验回放恢复。
- 回报、任务成功率、最终成功率和连续成功时间统计。
- 终端采用简洁输出：评估每轮完成后显示一行，训练每 5000 个交互步显示进度；详细指标保留在 CSV，警告和错误保持可见。
- Windows 与 Ubuntu CPU 局部环境、随机种子复现与环境接口测试。

训练框架已通过端到端检查。候选配置已完成累计 1000000 步训练。固定 5 场景中，590000 步检查点的曾成功率与结束成功率均为 80%，平均回报 863.96；最终 1000000 步模型的两项成功率均为 0，平均回报 190.62。另在相同 20 个新种子 20042～20061 上，590000 步模型的曾成功率为 50%、结束成功率为 35%，最终模型分别为 10% 和 0%。这些结果支持后期性能退化，同时显示最好模型仍未可靠覆盖新场景；未验证稳定收敛。原生成功条件只检查方块高度，接触诊断需单独评价。详见 [策略实测表现](01_RL/01_robosuite_Panda_Lift_SAC/docs/02_训练与评估接口.md#当前策略实测表现) 与 [20 场景对比报告](01_RL/01_robosuite_Panda_Lift_SAC/results/checkpoint_comparison_20seeds.json)。

590000 步模型在固定 seed=10043 的接触检查中，1000 步里有 963 步同时满足抬升条件和双侧指垫接触，连续成功 48.15 秒，结束仍成功。此结果支持该场景的持续夹持抬升，不代表其他场景或动作质量已验证，见 [接触检查报告](01_RL/01_robosuite_Panda_Lift_SAC/results/best_model_grasp_check.json)。

该场景夹持后有明显的手腕重定向和较大抬升。当前奖励未约束目标抬升位置、末端姿态或动作平滑性。训练日志和最终经验池离线抽样显示，部分运行存在价值学习异常，其中一组在经验池填满前已出现损失增长。退化根因及调参效果仍待控制变量验证。 [训练稳定性诊断](01_RL/01_robosuite_Panda_Lift_SAC/docs/02_训练与评估接口.md#训练稳定性诊断)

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
│   ├── 02_robosuite_Panda_Wipe_SAC_MPC/ # Wipe源码、配置与冻结基线摘要
│   ├── RL_course_learning/           # 强化学习基础练习
│   └── platform_checks/              # Windows / Ubuntu 环境检查与局部环境入口
├── requirements.txt
└── THIRD_PARTY_NOTICES.md
```

## Windows 安装

已验证 Python 3.11。虚拟环境保存在仓库内，不修改全局 Python。

```powershell
git clone https://github.com/45615355-coder/SAC_Robosuite.git
cd SAC_Robosuite
py -3.11 -m venv .venv-robosuite
& '.\.venv-robosuite\Scripts\python.exe' -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cpu
& '.\.venv-robosuite\Scripts\python.exe' -m pip install -r requirements.txt
```

依赖版本以 requirements.txt 为准；完整 Windows 环境快照见 [requirements-windows.txt](01_RL/platform_checks/requirements-windows.txt)。本机 Windows 与 Ubuntu 的网络计算均使用 CPU 版 PyTorch。AutoDL 已完成 CUDA 计算、模型与经验池重载检查，以及 100 万步的并行训练。robosuite 官方主要支持 Linux/macOS，Windows 可运行但需关注版本和渲染兼容性。

## 工作目录与跨平台部署

Windows 依赖安装在仓库根目录的 `.venv-robosuite/`，不安装到全局 Python。CPU 版 PyTorch 先从官方 CPU 索引安装，再安装项目依赖，避免默认选择其他构建版本。需要复建完整 Windows 依赖时，在同一局部环境中安装 `01_RL/platform_checks/requirements-windows.txt`。

项目按脚本所在位置定位配置与输出，不绑定某个盘符。切换工作目录时，应保留完整的 `models/`、`logs/` 和 `results/`，尤其是模型对应的 `logs/RUN_ID/config.json`；Windows 虚拟环境应在新位置重新创建。新建局部环境仍依赖本机安装的基础 Python，不能视作独立的便携 Python。

Windows 局部环境重建已验证：依赖检查、6 项接口测试、已有模型与经验池加载、固定场景回报复现、离屏渲染和原生窗口均通过，没有为验收启动训练。见 [环境重建验证](01_RL/platform_checks/results/environment_rebuild_result.json)。

Ubuntu 使用独立的 Linux 环境；不能复制 Windows 的 `Scripts/`、DLL 或整个虚拟环境来使用。代码、配置和本地训练成果可以转移，模型、日志和结果须保持对应目录结构。跨系统续训尚未验证。

## Ubuntu 使用

Ubuntu 22.04.5 / x86_64 使用仓库内的 Conda 前缀 `.venv-robosuite/`，Python 3.11.18、CPU PyTorch 2.14.1+cpu；其他核心版本与根依赖文件一致。环境与缓存都位于仓库内，不安装到系统 Python 或 Conda base。

在仓库根目录的 Bash 中执行：

```bash
source 01_RL/platform_checks/ubuntu_env.sh
"$rlPython" -m pip check
"$rlPython" -m unittest discover -s "$rlProject/tests" -v
```

`source` 仅设置当前终端的项目解释器与缓存变量，禁用用户级 Python 包，不改变默认 `python` 或 `PATH`。新建环境见 [Ubuntu 部署说明](01_RL/platform_checks/docs/Ubuntu部署.md)，评估、回放和手动训练命令见 [Bash 使用说明](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md#ubuntu-bash-命令)。Linux 实测包版本见 [Ubuntu CPU 依赖快照](01_RL/platform_checks/requirements-ubuntu-cpu.txt)。

Ubuntu 已通过依赖检查、6 项测试、已有模型与经验池加载及固定场景无窗口评估。590000 步模型在 seed=10043、1000 步回合中的回报为 973.7031342528215，结束仍成功，最长连续成功 48.15 秒；与 Windows 参考回报相差约 9.29×10⁻⁷。该对照只用于迁移验收，不是新场景泛化结果。离屏 RGB 图像为 240×320×3；原生窗口已完成 100 步策略回放并自动关闭，完整 1000 步窗口回放未完成。结果与边界见 [Ubuntu 验收报告](01_RL/platform_checks/results/environment_ubuntu_cpu_result.json)。验收未启动训练。

本机 CPU 的离线评估计时显示，固定 5 个种子使用 4 个进程时从 33.63 秒降至 17.20 秒，回报及成功指标一致。该结果来自独立测速，正式评估入口目前仍按场景顺序执行。见 [Ubuntu 验收报告](01_RL/platform_checks/results/environment_ubuntu_cpu_result.json)。

## AutoDL GPU 环境

AutoDL Ubuntu 22.04 的独立 Conda 环境 `robosuite_SAC` 使用 Python 3.11.18、PyTorch 2.14.1+cu130 和 RTX 3090。CUDA 小型计算与反向传播、核心库导入、Panda Lift 100 步零动作仿真，以及两次硬重置后的 EGL 离屏图像已通过。离屏绘图前需要显式绑定当前渲染上下文；仅生成正确尺寸的图像数组不能证明画面正常。

云端 6 项项目接口测试已通过，用时 4.785 秒。590000 步模型在 seed=10043 的 1000 步 CPU 推理评估中回报为 973.703134818847，结束成功，连续成功 48.15 秒，与本机参考回报相差约 5.66×10⁻⁷；这不是 GPU 训练测速或泛化评估。GPU 短程策略更新和模型/经验池重载已通过，实际续训仍待验证。

现有基线和原有模型配置仍指定 CPU，不会因安装 GPU PyTorch 自动改为 CUDA。[GPU 接口检查配置](01_RL/01_robosuite_Panda_Lift_SAC/configs/interface_check_gpu.json) 已由使用者手动完成 128 步新策略检查：实际设备 CUDA、96 次更新、actor 参数改变且全部参数有限；模型和 128 条经验重载及 GPU 动作计算通过。这是小型流程检查，不是正式抓取实验或 GPU 加速结论。环境放系统盘以供保存镜像，数据盘不包含在镜像中。见 [AutoDL 部署与验收](01_RL/platform_checks/docs/AutoDL部署.md) 和 [验证摘要](01_RL/platform_checks/results/environment_autodl_gpu_result.json)。

镜像 `robosuite_SAC_GPU_v1` 已在 RTX 4090 新实例上通过依赖与 CUDA 运算检查。Panda Lift 提供 [经验池容量对照配置](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md#经验池容量对照)，两组计划各从零训练 100 万步，仅改变 20 万与 100 万条容量。已完成的百万步结果来自不同的并行配置，单变量容量对照仍待完成。

20 万条经验池配置也提供 [CPU 版本](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md#20-万条经验池的-cpu-运行)，可在同一台实例上按相同参数对比 CPU 和 CUDA 的运行速度。

Panda Lift 也支持 [4 环境并行采样](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md#4-环境并行采样)。四个 CPU 子进程共享 100 万条容量的经验池，CUDA 每收集 4 条经验执行 4 次梯度更新。100 万训练步按所有环境合计。

[8 环境配置](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md#8-环境采样与-50-万条经验池)提供 50 万条共享经验池、合计 100 万步的新训练。每批采集 8 条并执行 8 次更新。并发实验的耗时受共享 CPU/GPU 影响，比较经验池效果时也需固定采样环境数。

[8 环境纯 CPU 配置](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md#8-环境纯-cpu-与-100-万条经验池)使用 100 万条共享经验池和合计 100 万步的预算。在同一实例还运行三组 CUDA 训练时，8 环境纯 CPU 从 1 万到 3 万步的实测是 51.42 步/秒，包含定期评估和保存。

AutoDL 完成了三组 100 万步训练。使用 20 万条经验池的 16 环境 CPU 组在 Ubuntu 本机的新场景复评中，最终模型 5 轮里 4 轮曾抬起、1 轮保持到结束。另两组 CUDA 最终模型在同样的五轮中均未抬起。详细配置、耗时和检查点表现见 [多环境训练与复评](01_RL/01_robosuite_Panda_Lift_SAC/README.md#多环境训练与复评)。

同一 AutoDL 实例上，Panda Lift 的 2 万到 3 万训练步窗口含定期评估和检查点保存，CPU 为 43.86 步/秒，RTX 4090 CUDA 为 34.36 步/秒。笔记本 Windows CPU 的历史同区间为 45.45 步/秒，该记录来自续训，只作参考。见 [环境验收摘要](01_RL/platform_checks/results/environment_autodl_gpu_result.json)。

### MuJoCo Warp GPU 物理仿真

独立 Conda 环境 `robosuite_mjwarp` 已在 AutoDL RTX 3090 和从镜像恢复的 RTX 3080 Ti 实例上通过批量刚体接触仿真与 PyTorch 共享显存检查。Panda Lift 固定控制量测试中，同机 CPU 单环境达到 20,213 物理子步/秒，3080 Ti 的 Warp 128 环境合计达到 177,966 物理子步/秒。物理测试使用同一初始状态的副本，训练吞吐使用下述包含控制和 SAC 更新的计时窗口。 [部署与验收](01_RL/platform_checks/docs/AutoDL部署.md#mujoco-warp-批量仿真验收) · [Panda Lift 实测](01_RL/01_robosuite_Panda_Lift_SAC/README.md#panda-lift-物理步进测速)

Panda Lift 的 16 环境 OSC 与 Warp 联合步进已在 RTX 3080 Ti 上通过短程检查。以 2 万到 3 万步的检查点间隔计时，含定期评估和保存，CUDA Graph 将训练吞吐从 **24.58** 提升到 **36.40 步/秒**。独立 512 步同卡对照中，两种模式分别达到 **27.22** 和 **46.84 步/秒**，并通过两轮短轨迹核对。[实测数据](01_RL/platform_checks/results/environment_autodl_gpu_result.json) · [Warp 性能诊断](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md#warp-性能诊断)

使用同样的 CUDA Graph 训练配置，RTX 4090 实例在该窗口达到 **66.58 步/秒**，是 RTX 3080 Ti 实例的 1.83 倍。4090 同机对照中，采样降至 4 个环境后达到 **36.68 步/秒**。这些计时包含 CPU 评估和检查点保存。[实测数据](01_RL/platform_checks/results/environment_autodl_gpu_result.json)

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

## 项目说明文件

每个编号复现项目维护项目根目录和 `scripts/` 两级文件说明，并在项目根目录集中维护使用命令。新增程序、路径或参数时，同步更新对应说明。

Panda Lift 当前入口：

- [文件说明](01_RL/01_robosuite_Panda_Lift_SAC/文件说明.md)：各文件夹和主要文件的用途。
- [程序说明](01_RL/01_robosuite_Panda_Lift_SAC/scripts/文件说明.md)：每个程序的职责、入口与输出。
- [使用说明](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md)：训练、评估、回放、恢复和检查命令，含参数含义及省略后的默认行为。

## Panda Wipe 视觉与力反馈

[Panda Wipe](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/README.md)使用固定RGB特征、腕部去偏力与本体状态组成23维观测，3维平移意图经OSC完整姿态保持执行，20Hz/500纯任务步，物理使用CPU MuJoCo。当前为V1可见优先+PBRS并取消contact/press持续正收益；阶段一已冻结工程基线，原门禁未通过、未盲测，MPC和独立安全层尚未实现。

云端NVIDIA EGL/CUDA、每点15个既有诊断场景：主力seed42_950k擦拭97.00%±8.16pp、原生成功12/15、安全95为13/15；参照seed100_975k为97.73%±3.63pp、10/15和12/15。90局本批零碰撞/限位/控制步超60N，仍有尾部接触停滞与往返。逐点Wilson区间、门禁失败项和限制见[验证摘要](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/docs/阶段一工程基线与验证摘要.md)。不将重复检查点当独立N=45样本，40001～40020继续保留。

- [文件说明与版本索引](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/文件说明.md)
- [使用说明](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/使用说明.md)及[程序说明](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/scripts/文件说明.md)

代码、配置、测试和小型统计摘要随仓库提供；权重、经验池、原始日志及私人交接不公开分发。下一步先核查关节控制接口与已有QP求解器，再在同冻结SAC/同关节底层上验证DLS与运动学MPC。当前没有阶段二实现或启动命令。

## 实验定义

Panda Lift策略直接读取仿真中的物体与机器人状态，不使用相机识别；Wipe使用上述固定RGB特征。SAC 输出运动意图，robosuite 的 OSC_POSE 控制器负责力矩执行。

官方成功判据是方块中心高于桌面 4 cm，不要求持续夹持；项目同时记录结束成功率和最长连续成功时长。超时按截断处理，避免将时间上限误当作自然终止。

- [任务与奖励定义](01_RL/01_robosuite_Panda_Lift_SAC/docs/01_Lift任务定义.md)
- [训练、评估与恢复接口](01_RL/01_robosuite_Panda_Lift_SAC/docs/02_训练与评估接口.md)
- [验证摘要](01_RL/01_robosuite_Panda_Lift_SAC/results/validation_summary.json)

## 依赖与来源

- [robosuite](https://github.com/ARISE-Initiative/robosuite)：机器人任务、模型和控制器。
- [MuJoCo](https://github.com/google-deepmind/mujoco)：动力学与接触仿真。
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)：SAC 实现。

这是基于成熟框架组织的任务实验，不宣称从零实现 SAC 或严格复现 robosuite 历史论文基准。模型、经验回放、原始日志、虚拟环境及课程教材不纳入 Git；实验在本地生成输出。第三方许可见 [来源说明](THIRD_PARTY_NOTICES.md)。
