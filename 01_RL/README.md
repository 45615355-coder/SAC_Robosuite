# 强化学习学习与复现

- [01_robosuite_Panda_Lift_SAC](01_robosuite_Panda_Lift_SAC/)：Panda Lift 的 SAC 训练、评估与回放。
- [02_robosuite_Panda_Wipe_SAC_MPC](02_robosuite_Panda_Wipe_SAC_MPC/文件说明.md)：单目RGB/腕力/状态SAC，阶段一工程基线冻结，MPC未实现。
- [RL_course_learning](RL_course_learning/)：随机采样、Monte Carlo 等基础练习。
- [platform_checks](platform_checks/)：Windows / Ubuntu / AutoDL 环境检查、Linux 局部环境入口与依赖快照；历史短程训练检查需用户手动运行。

各任务独立维护 scripts、configs、tests、docs；运行输出按 models、logs、results 分类。安装与项目入口见仓库根目录 README。

每个编号复现项目（`01_…`、`02_…`、`03_…` 等）采用统一说明结构：

- 项目根目录 `文件说明.md`：解释各文件夹与主要文件用途。
- `scripts/文件说明.md`：解释所有程序职责、入口和输出。
- 项目根目录 `使用说明.md`：集中列出命令、参数含义、默认值与省略参数后的行为。

新增或修改程序时同步维护这些文件，不为每个子文件夹重复创建说明。当前示例见 [Panda Lift 使用说明](01_robosuite_Panda_Lift_SAC/使用说明.md)。

各工作目录使用自己的局部环境。Windows 使用 venv，Ubuntu 使用独立的 Conda 前缀 `.venv-robosuite/`，互不混用。Ubuntu CPU 环境已通过依赖检查、6 项测试、已有模型及经验池加载和固定场景推理；完整结果见 [Ubuntu 验收报告](platform_checks/results/environment_ubuntu_cpu_result.json)。依赖和平台边界见根目录 README。

Ubuntu 在仓库根目录执行 `source 01_RL/platform_checks/ubuntu_env.sh` 后，通过 `"$rlPython"` 调用项目；该入口只设置当前终端的解释器路径和项目内缓存，不启动训练。完整命令见 [Bash 使用说明](01_robosuite_Panda_Lift_SAC/使用说明.md#ubuntu-bash-命令)。

AutoDL 的 `robosuite_SAC` 环境已通过 CUDA 计算、Panda Lift 物理仿真、NVIDIA EGL 离屏检查和项目接口测试。128 步 GPU 接口检查完成 96 次策略更新，模型和经验池重载通过。完整百万步训练和复评使用独立配置记录，云端实际续训仍待验证。 [云端部署说明](platform_checks/docs/AutoDL部署.md) · [多环境训练与复评](01_robosuite_Panda_Lift_SAC/README.md#多环境训练与复评)

RTX 4090 实例的镜像恢复通过依赖和 CUDA 运算检查。独立 Warp 环境已完成 Panda Lift 的 CUDA Graph 训练吞吐复测。 [Warp 训练吞吐复测](01_robosuite_Panda_Lift_SAC/使用说明.md#cuda-graph-训练吞吐复测)

Panda Wipe当前配置与代码保留四个兼容实现；原门禁未通过、盲测未使用，已完成90局同平台摸底与尾部机制诊断。主力seed42_950k平均擦拭97.00%、原生成功12/15、安全95为13/15；参照seed100_975k为97.73%、10/15和12/15。定义、Wilson区间及限制见[验证摘要](02_robosuite_Panda_Wipe_SAC_MPC/docs/阶段一工程基线与验证摘要.md)。阶段一不再重训，后续运动学MPC尚未开发。
