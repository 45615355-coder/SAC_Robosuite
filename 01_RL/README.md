# 机器人强化学习实验

[仓库首页](../README.md) / **01_RL** · [文档导航](../docs/阅读指南.md)

这里包含两个 Panda 任务、共用的平台检查和基础采样练习。先从任务主页了解实现与结果，再按对应使用说明运行；各任务的观测、成功定义和模型配置不能互换。

## 选择任务

| | Panda Lift | Panda Wipe |
|---|---|---|
| 目标 | 抓取并持续抬起方块 | 用固定单目视觉与力反馈完成桌面擦拭 |
| 观测 | 60 维机器人/物体仿真状态 | 23 维 RGB 特征、去偏力与机器人状态 |
| 策略动作 | 6 维末端运动 + 夹爪 | 3 维末端平移，OSC 保持完整姿态 |
| 当前能力 | 训练、评估、回放、恢复、CPU/Warp 性能对照 | 多环境 SAC、感知记忆、奖励分项、绑定校验、双轨日志 |
| 当前边界 | 后期退化；最好模型的泛化仍有限 | 阶段一工程冻结，原门禁未过；MPC 尚未实现 |
| 项目主页 | [Lift README](01_robosuite_Panda_Lift_SAC/README.md) | [Wipe README](02_robosuite_Panda_Wipe_SAC_MPC/README.md) |
| 文件 / 程序 | [文件说明](01_robosuite_Panda_Lift_SAC/文件说明.md) · [程序说明](01_robosuite_Panda_Lift_SAC/scripts/文件说明.md) | [文件说明](02_robosuite_Panda_Wipe_SAC_MPC/文件说明.md) · [程序说明](02_robosuite_Panda_Wipe_SAC_MPC/scripts/文件说明.md) |
| 运行方法 | [Lift 使用说明](01_robosuite_Panda_Lift_SAC/使用说明.md) | [Wipe 使用说明](02_robosuite_Panda_Wipe_SAC_MPC/使用说明.md) |

## 共享模块

- [platform_checks](platform_checks/README.md)：Windows / Ubuntu / AutoDL 环境、渲染、加载验证与依赖快照。
- [RL_course_learning](RL_course_learning/README.md)：Monte Carlo 随机采样练习，独立于机器人训练。
- [训练调试教程](01_robosuite_Panda_Lift_SAC/docs/02_训练与评估接口.md#lift-训练调试教程)：采样环境数、经验池、更新比例、设备分工与对照方法。

## 如何使用现有环境

Ubuntu 在仓库根目录执行：

```bash
source 01_RL/platform_checks/ubuntu_env.sh
"$rlPython" -m pip check
```

共享入口默认还设置 Lift 的 `rlProject`。使用 Wipe 时，按其使用说明另外设置 `wipeProject`，不要将 Lift 的项目变量用于 Wipe 命令。Windows venv 与 Linux Conda 前缀独立创建；AutoDL 使用服务器自己的环境。[部署说明](platform_checks/README.md)

## 结果与复现边界

Lift 的 590k / final 20 场景配对结果见 [验证报告](01_robosuite_Panda_Lift_SAC/results/checkpoint_comparison_20seeds.json)。Wipe 六模型云端摸底、Wilson 区间、模型哈希及未通过门禁见 [工程验证摘要](02_robosuite_Panda_Wipe_SAC_MPC/docs/阶段一工程基线与验证摘要.md)。

Wipe 当前主力为 50 万池 seed42 / 950k，参照为 seed100 / 975k。阶段一停止重训，保留 `40001～40020`；工程冻结不等于可靠部署或最终盲测验收。具体残余接触行为和阶段二规划在 Wipe 主页描述。

任务根目录与 `scripts/` 维护两级文件指南，命令集中于任务根目录使用说明。Wipe 各轮保留独立源码/配置作为版本归档。源码与精选报告公开，模型、经验池、原始日志和私人交接保留本地。
