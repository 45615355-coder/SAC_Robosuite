# SAC_Robosuite

**从 Panda 抓取到视觉与力反馈接触操作的强化学习实验。**

基于 MuJoCo、robosuite 和 Stable-Baselines3，提供任务封装、SAC 训练、配置绑定、独立评估与回放。重点是把策略表现、仿真吞吐和失败机制分开验证，并为后续运动学 MPC 接入建立可追溯的工程基线。

[**Panda Lift**](01_RL/01_robosuite_Panda_Lift_SAC/README.md) · [**Panda Wipe**](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/README.md) · [**环境部署**](01_RL/platform_checks/README.md) · [**文档导航**](docs/阅读指南.md)

> **当前状态**：Lift 已完成训练、迁移与 CPU/Warp 吞吐验证，仍有长期学习退化；Wipe 阶段一已冻结工程基线，原准入门禁未通过、最终盲测未使用。Wipe 阶段二 MPC 与独立安全层尚未实现。

## 项目一览

| 项目 | 输入 → 动作 | 已有实现 | 阅读入口 |
|---|---|---|---|
| **01 · Panda Lift** | 60 维仿真状态 → 6 维末端运动 + 夹爪 | SAC、评估、回放、恢复；CPU 多环境与 Warp 路径 | [实现与结果](01_RL/01_robosuite_Panda_Lift_SAC/README.md) · [使用说明](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md) |
| **02 · Panda Wipe** | 单目 RGB 特征 + 腕部力 + 本体状态，共 23 维 → 3 维平移 | 可见目标优先、遮挡记忆、PBRS、OSC 姿态保持、模型绑定 | [实现与结果](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/README.md) · [使用说明](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/使用说明.md) |
| **平台检查** | Windows / Ubuntu / AutoDL | 独立环境、渲染、依赖与加载检查；精选验收报告 | [平台矩阵](01_RL/platform_checks/README.md) |
| **基础练习** | 随机采样 → Monte Carlo 估计 | C++ 圆周率估计，不含策略学习 | [练习说明](01_RL/RL_course_learning/README.md) |

Lift 与 Wipe 的成功定义不同，成绩分别报告，不跨任务排名。项目不修改虚拟环境内的第三方库源码。


## RCM机器人控制代码导读

机器人1单臂导读从 Qt 和 Maestro 各自的 `main()` 开始，沿一次模式3操作解释主手和 FBG 采集、Modbus 收发、轴准备、同步回调计算及三轴速度写入。末尾跟踪松开主手、停止、断连和进程退出，并列出位置反馈与指令过期处理的缺口。文中结论依据源码静态核对。

[**从两个 main() 开始阅读**](03_kinematics/控制流程导读.md#startup) · [实时计算与写轴](03_kinematics/控制流程导读.md#step-14) · [现有不足](03_kinematics/控制流程导读.md#limits) · [阅读入口与快照说明](03_kinematics/README.md) · [函数索引](03_kinematics/函数索引.md)

## 系统分工

```mermaid
flowchart LR
    Task[任务环境与观测] --> Policy[SAC 策略]
    Policy --> Control[动作映射与 OSC]
    Control --> Sim[物理仿真]
    Sim --> Task
    Task --> Record[配置、检查点与指标]
    Record --> Eval[独立评估与行为诊断]
```

| 计算环节 | Lift 标准路径 | Lift Warp 实验路径 | Wipe 当前路径 |
|---|---|---|---|
| 物理仿真 | CPU MuJoCo | MuJoCo Warp GPU 批量步进 | **CPU MuJoCo** |
| 网络更新 | CPU 或 CUDA | CUDA SAC | 云端 CUDA |
| 图像 | 策略不读取图像 | 策略不读取图像 | 固定 RGB；云端 NVIDIA EGL |
| 已知边界 | 并行采样不保证学习质量 | NumPy 经验池/VecEnv 边界、CPU 重置与评估仍存在 | EGL 渲染与 CUDA 网络不等于 GPU 物理 |

Warp 的物理子步速度与包含控制、更新、评估、保存的训练速度是不同口径。详细数据见 [Lift 吞吐验证](01_RL/01_robosuite_Panda_Lift_SAC/README.md#panda-lift-物理步进测速)。

## 代表性结果

### Panda Lift：抓取能力与训练退化

同一组 20 个新场景、确定性评估：

| 检查点 | 回合内曾成功 | 结束时仍成功 | 平均回报 |
|---|---:|---:|---:|
| 590k | 10/20 | 7/20 | 518.28 |
| 1000k final | 2/20 | 0/20 | 144.79 |

结果支持后期性能退化，最好检查点也未可靠覆盖全部场景。原生成功只检查抬升高度；持续夹持与动作质量需额外诊断，不能据此直接认定经验池大小是退化原因。[20 场景报告](01_RL/01_robosuite_Panda_Lift_SAC/results/checkpoint_comparison_20seeds.json) · [训练稳定性](01_RL/01_robosuite_Panda_Lift_SAC/README.md#训练稳定性)

### Panda Wipe：高覆盖率与尾部失败并存

RTX 4090 / NVIDIA EGL / CUDA 同平台，每模型 15 个既有诊断场景：

| 冻结工程模型 | 擦拭率均值 ± 样本标准差（百分点） | 完整成功 `SR@100%` | 安全联合 `SR@95%` |
|---|---:|---:|---:|
| 主力：50 万池 seed42 / 950k | 97.00% ± 8.16 | 12/15（80.0%） | 13/15（86.7%） |
| 参照：50 万池 seed100 / 975k | 97.73% ± 3.63 | 10/15（66.7%） | 12/15（80.0%） |

安全 `SR@95%` 同时要求擦拭 ≥95%、无碰撞/限位、控制步去偏力不超 60 N；不替代原生完整成功。主力完整成功率的 Wilson 95% 区间为 **54.8%～93.0%**。

六模型共 90 个模型—场景运行，本批无碰撞、限位或控制步去偏力超 60 N；仍有 27 局超时。场景已参与诊断与选择，**不是未见盲测**；同题三个检查点不能合并成 N=45 独立样本。两组原三点联合门禁均未通过，`40001～40020` 保留。[全部结果与边界](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/docs/阶段一工程基线与验证摘要.md)

## 从哪里开始

| 你的目的 | 建议顺序 |
|---|---|
| 先了解研究内容 | 本页 → [Lift](01_RL/01_robosuite_Panda_Lift_SAC/README.md) / [Wipe](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/README.md) |
| 配置环境 | [平台检查](01_RL/platform_checks/README.md) → 对应操作系统部署说明 → 依赖/接口检查 |
| 运行已有模型 | 项目使用说明 → 准备模型及原配置 → 确定性评估 → 回放 |
| 阅读或扩展程序 | 项目文件说明 → scripts 程序说明 → 配置与测试 |
| 分析训练或调参 | [Lift 训练调试教程](01_RL/01_robosuite_Panda_Lift_SAC/docs/02_训练与评估接口.md#lift-训练调试教程) → [实验口径说明](docs/阅读指南.md#如何理解实验结果) |

### Ubuntu 使用

已有项目环境时，从仓库根目录的 Bash 执行：

```bash
source 01_RL/platform_checks/ubuntu_env.sh
"$rlPython" -m pip check
```

这两行不安装依赖、不运行训练。`source` 仅设置当前终端的项目解释器、用户包隔离和项目内缓存，不修改系统 Python、Conda base 或 shell 启动文件。环境未创建时先看 [Ubuntu 部署](01_RL/platform_checks/docs/Ubuntu部署.md)。

### Windows 安装

Windows 使用项目内 venv，Ubuntu 使用独立 Linux Conda 前缀，两者不能直接复制混用。安装命令与版本快照见 [Lift 环境重建](01_RL/01_robosuite_Panda_Lift_SAC/使用说明.md#0-局部环境重建与迁移) 和 [Windows 验证说明](01_RL/platform_checks/docs/Windows_robosuite验证记录.md)。

### AutoDL GPU 环境

云端环境、NVIDIA EGL 上下文、镜像与数据盘边界见 [AutoDL 部署与验收](01_RL/platform_checks/docs/AutoDL部署.md)。CPU PyTorch、CUDA PyTorch、渲染后端分别核查；只看到 GPU 或生成正确尺寸的数组不足以证明整条链路正常。

当前核心版本为 Python 3.11、robosuite 1.5.2、MuJoCo 3.9.0、SB3 2.9.0；依赖以 [requirements.txt](requirements.txt) 和平台快照为准，独立 Warp 环境另见部署说明。

## 仓库结构与产物

```text
SAC_Robosuite/
├── README.md                         # 仓库总览
├── docs/阅读指南.md                    # 文档地图与实验口径
├── 01_RL/
│   ├── 01_robosuite_Panda_Lift_SAC/    # 抓取、训练与吞吐实验
│   ├── 02_robosuite_Panda_Wipe_SAC_MPC/# 视觉与力反馈擦拭
│   │   ├── 阶段一训练_v1/ … v3/       # 隔离保留的实现版本
│   │   └── 阶段一训练_v4/             # 当前工程基线
│   ├── platform_checks/              # 平台部署与验收
│   └── RL_course_learning/           # 基础练习
├── requirements.txt
└── THIRD_PARTY_NOTICES.md
```

**仓库包含**源码、配置、测试、使用说明和精选小型验证报告。**需另行准备**训练权重、原模型绑定、经验池与运行日志；虚拟环境、原始视频、私人交接和课程教材不随代码分发。克隆后可以阅读及检查接口，不能直接回放未提供的模型。

每个编号项目通过 `README.md` 介绍实现，通过 `文件说明.md` 与 `scripts/文件说明.md` 导航，通过 `使用说明.md` 集中提供命令。所有训练由使用者手动启动；Wipe 阶段一当前不再重训或续训。

## 后续方向

Wipe 阶段二计划接入运动学 MPC 与独立安全层，验证运动平滑、工作空间及关节约束，先核查关节执行接口与求解器。MPC 不建接触力预测模型，不预先保证消除全部尾部失败。后续 RCM 膜剥离另需验证任务模型和显微力标准，不能直接照搬 Wipe 阈值。[阶段二边界](01_RL/02_robosuite_Panda_Wipe_SAC_MPC/README.md#阶段二方向运动学-mpc-与独立安全层)

## 依赖与来源

[robosuite](https://github.com/ARISE-Initiative/robosuite) 提供任务、机器人与控制器；[MuJoCo](https://github.com/google-deepmind/mujoco) 提供物理求解；[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 提供 SAC。本仓库组织任务实验与工程验证，不宣称从零实现 SAC 或严格复现历史论文基准。第三方来源与许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
