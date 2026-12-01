# 平台环境检查

提供 robosuite 与 SAC 的短程兼容性检查，验证环境创建、参数更新、模型保存加载和独立评估。测试模型用于接口检查，不代表学会抓取。

Ubuntu 部署验收不调用任何训练入口，使用已有测试和保存模型。Windows 与 Linux 环境分别创建，不混用。

[仓库首页](../../README.md) / [RL 实验](../README.md) / **平台检查**

## 按平台选择

| 平台 | 部署与使用 | 验证范围 |
|---|---|---|
| Windows CPU | [环境说明](docs/Windows_robosuite验证记录.md) | 局部 venv、Lift 接口与重建 |
| Ubuntu CPU | [部署说明](docs/Ubuntu部署.md) | 独立 Linux 前缀、加载、固定场景与渲染 |
| AutoDL CUDA / EGL | [部署说明](docs/AutoDL部署.md) | 网络更新、渲染、模型重载与实测吞吐 |
| 独立 Warp 环境 | [批量仿真验收](docs/AutoDL部署.md#mujoco-warp-批量仿真验收) | Lift 批量物理与短程闭环；Wipe 未使用此路径 |

依赖检查、原生仿真、策略评估与短程训练是不同验证层级。下方 `check_sac.py` 会更新策略；单纯检查现有环境时使用部署文档中的不训练流程。

## 内容

- scripts/check_sac.py：256 步 SAC 流程检查。
- requirements-windows.txt：已验证环境的依赖版本快照。
- results/sac_smoke_result.json：测试结果摘要。
- docs/Windows_robosuite验证记录.md：环境与验证说明。
- ubuntu_env.sh：通过 `source` 设置当前 Bash 的项目解释器、项目内缓存及用户包隔离；不安装或训练。
- requirements-ubuntu-cpu.txt：Linux CPU 环境的实测依赖快照。
- docs/Ubuntu部署.md：独立 Conda 前缀的创建方法与不训练验收命令。
- results/environment_ubuntu_cpu_result.json：Ubuntu 不训练验收结果及验证边界。
- docs/AutoDL部署.md：云端独立 GPU 环境、EGL 上下文要求、日志保存与镜像边界。
- results/environment_autodl_gpu_result.json：CUDA、Panda Lift 仿真、离屏图像、训练接口、模型重载及吞吐实测摘要。

## 运行

在仓库根目录执行：

```powershell
& '.\.venv-robosuite\Scripts\python.exe' -u '.\01_RL\platform_checks\scripts\check_sac.py'
```

模型保存到本目录 models，结果保存到 results。重复运行会覆盖同名验证文件；模型不纳入 Git。

## 局部环境重建验收

[环境重建验证](results/environment_rebuild_result.json) 记录新建 Windows 局部环境后的依赖、6 项接口测试、已有模型与经验池加载、固定场景回报复现、离屏和原生窗口检查。验收不进行训练；上述 `check_sac.py` 是另行手动执行的历史短程训练检查入口。

Ubuntu 已通过依赖检查、6 项测试、模型与经验池加载和固定场景评估，以及离屏图像和原生窗口 100 步策略回放；完整 1000 步窗口回放未完成。结果见 [Linux 验收报告](results/environment_ubuntu_cpu_result.json)，复建方法见 [Ubuntu 部署说明](docs/Ubuntu部署.md)。不要用 `check_sac.py` 或 `train.py` 的短程训练代替不训练验收。

在仓库根目录的 Bash 中使用现有环境：

```bash
source 01_RL/platform_checks/ubuntu_env.sh
"$rlPython" -m pip check
"$rlPython" -m unittest discover -s "$rlProject/tests" -v
```

CPU 版 PyTorch 不提供 CUDA 网络计算；本机图形驱动负责的 MuJoCo 渲染另行验收。模型和经验池可加载不代表跨系统训练已验证。

固定 1000 步离线评估中，`env.step` 合计 5.57 秒，CPU 策略推理合计 0.24 秒。对相同模型和固定 5 个种子进行独立评估，串行耗时 33.63 秒，4 个 CPU 进程耗时 17.20 秒，含各自初始化。回报及成功指标一致。该测速未进行训练，见 [Ubuntu 验收报告](results/environment_ubuntu_cpu_result.json)。

## AutoDL GPU 环境

Python 3.11.18 / PyTorch 2.14.1+cu130 / RTX 3090 已通过小型 CUDA 前向与反向传播、核心库导入、100 步零动作仿真、两次硬重置后的 NVIDIA EGL 离屏检查，以及当时的 6 项项目接口测试（4.785 秒）。每次绘图前需显式调用当前 robosuite 渲染上下文的 `gl_ctx.make_current()`。已有 590000 步模型的固定 seed=10043 CPU 推理评估回报为 973.703134818847，结束成功、连续成功 48.15 秒。手动 GPU 接口检查完成 128 步、96 次更新，CUDA 模型、128 条经验加载和动作计算通过。 [部署说明](docs/AutoDL部署.md) · [验收摘要](results/environment_autodl_gpu_result.json)

RTX 4090 实例已从镜像恢复 `robosuite_SAC` 环境，`pip check` 和 CUDA 张量运算通过。百万步实验及其抓取复评在任务文档中记录，云端实际续训仍待验证。 [多环境训练与复评](../01_robosuite_Panda_Lift_SAC/README.md#多环境训练与复评)

`robosuite_mjwarp` 已在 RTX 3090 和从镜像恢复的 RTX 3080 Ti 上通过 CUDA 反向传播、128 环境方块落地与 Warp 到 PyTorch 的零拷贝检查。[MuJoCo Warp 批量仿真验收](docs/AutoDL部署.md#mujoco-warp-批量仿真验收)
