# AutoDL GPU 环境与验收

使用 AutoDL 官方 Miniconda / Ubuntu 22.04 基础镜像，在系统盘建立名为 `robosuite_SAC` 的独立 Conda 环境。镜像预装 Python、CUDA Toolkit 与项目环境中的 Python、PyTorch CUDA 运行库是不同层次；当前验证组合为 Python 3.11.18、PyTorch 2.14.1+cu130、RTX 3090。

环境名称不等于 AutoDL 镜像名称。保存镜像会包含系统盘，不包含 `/root/autodl-tmp` 数据盘。环境与代码放系统盘，下载缓存、检查日志与较大的训练输出放数据盘；重要实验输出另行备份。

## 当前验证边界

已验证 CUDA 小型矩阵计算与反向传播、核心库导入、Panda Lift 的 60 维观测和 7 维动作、100 步零动作物理仿真，以及连续两次硬重置后的 NVIDIA EGL 离屏图像。截图经查看，能正常显示机械臂、桌面和方块。报告见 [GPU 环境验收摘要](../results/environment_autodl_gpu_result.json)。

项目 6 项接口测试已全部通过，用时 4.785 秒，覆盖种子复现、超时与成功语义和终端输出。已有 590000 步模型保持原配置进行 CPU 推理，seed=10043 的 1000 步回报为 973.703134818847、结束成功、连续成功 48.15 秒，与本机参考回报相差约 5.66×10⁻⁷。控制台单回合耗时 8.9 秒不是 GPU 训练测速。

GPU 接口检查完成 128 步和 96 次更新，实际设备为 CUDA，actor 参数改变且全部参数有限。重新加载 CUDA 模型、128 条经验并计算有界有限动作通过。该检查使用 `[32, 32]` 网络和 20 步回合。百万步长训练及抓取复评单独记录，云端实际续训仍待验证。 [多环境训练与复评](../../01_robosuite_Panda_Lift_SAC/README.md#多环境训练与复评)

安装完成后的 `pip check` 已通过。Pip/Conda 环境导出与检查日志已确认写入系统盘。

镜像 `robosuite_SAC_GPU_v1` 在 RTX 4090 实例上通过 `pip check` 和 CUDA 张量运算。恢复后的 PyTorch 为 `2.14.1+cu130`，宿主驱动为 `595.71.05`。EGL 图像验收来自 RTX 3090 实例。

在该实例上，以相同的 20 万条经验池配置从零训练，2 万到 3 万步的耗时为 CPU 228 秒、CUDA 291 秒。计时包括 3 万步的定期评估和保存。笔记本 Windows CPU 的历史同区间耗时 220 秒，来自从 1.5 万步开始的续训。详细口径见 [环境验收摘要](../results/environment_autodl_gpu_result.json)。

## 依赖与渲染

核心版本与本机 CPU 环境保持一致，PyTorch 使用 GPU 构建。不能原样安装 `requirements-ubuntu-cpu.txt`，其中固定了 CPU 构建。根目录 `requirements.txt` 中 `torch==2.14.1` 可以由已安装的 `2.14.1+cu130` 满足。

官方 CUDA 安装源提供 GPU 主包；PyPI 镜像用于一般 Python 依赖。清华 PyPI 地址是 `https://pypi.tuna.tsinghua.edu.cn/simple`，`/ubuntu/` 是 apt 软件源，不能作为 pip 索引。下载速度取决于服务器到源站的实际链路，不保证某个镜像始终更快。

容器需要 EGL 入口库 `libEGL.so.1`，Ubuntu 对应软件包为 `libegl1`。仅 NVIDIA 厂商库 `libEGL_nvidia.so.0` 和厂商 JSON 存在，不代表入口库已经齐全。此运行库属于容器系统依赖，保存系统盘镜像时一同保留；不需要重新安装宿主 NVIDIA 驱动。

当前 robosuite 离屏检查在每次硬重置之后、绘图之前显式绑定当前环境的上下文：

```python
context = env.sim._render_context_offscreen
context.gl_ctx.make_current()
rgb = env.sim.render(width=320, height=240, camera_name="agentview")
```

上述调用使用 robosuite 1.5.2 的内部接口，仅用于该版本的检查。还需检查 `GL_VENDOR`、`GL_RENDERER` 和实际图像，不能只凭数组形状或非零标准差判断渲染正常。这不是对安装包源代码的修改，也没有为正式程序新增相机观测；后续视觉模块需要自行正确管理上下文。

## 终端、日志与项目检查

长时间任务在服务器的 `screen` 会话内运行；新终端重新激活环境。SSH 断开后会话可恢复，实例关机、重启或程序异常仍会终止任务。已经保存的代码和依赖不因 SSH 断开而消失。

以下命令从仓库根目录的 Bash 执行，仅检查、不训练：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate robosuite_SAC
export PYTHONNOUSERSITE=1
export MUJOCO_GL=egl
rlPython="$CONDA_PREFIX/bin/python"
rlProject='01_RL/01_robosuite_Panda_Lift_SAC'
rlReports='/root/autodl-tmp/rl-reports'
mkdir -p "$rlReports"
set -o pipefail
"$rlPython" -m pip check 2>&1 | tee "$rlReports/project-dependency-check.log"
"$rlPython" -m unittest discover -s "$rlProject/tests" -v \
  2>&1 | tee "$rlReports/project-tests.log"
```

公开 Git 仓库不附带模型。单独迁入模型时须保留配套 `logs/RUN_ID/config.json`。已有模型的固定场景检查见 [项目使用说明](../../01_robosuite_Panda_Lift_SAC/使用说明.md#autodl-gpu-环境下的项目检查)。

原有模型配置和候选基线的 `device` 当前均为 `cpu`。安装 GPU PyTorch 不会自动改成 GPU 策略训练；训练入口没有 `--device` 参数，恢复入口仍读取原运行配置。`configs/interface_check_gpu.json` 在原 128 步接口检查配置基础上只改变用途说明和 `device=cuda`，已完成上文短程验证。它会训练一个新的小型测试策略，须由使用者手动启动；配置和命令见 [GPU 流程检查](../../01_robosuite_Panda_Lift_SAC/使用说明.md#128-步-gpu-流程检查)。

## 保存镜像前

环境验证完成后保存实际依赖清单和检查报告；检查日志不是完整的依赖清单。环境清单与必要验证报告需保留在系统盘，数据盘的日志不会进入镜像。在激活 `robosuite_SAC` 后执行以下记录命令，不安装软件或训练：

```bash
rlEnvironmentRecords='/root/robosuite_SAC_environment'
mkdir -p "$rlEnvironmentRecords"
set -o pipefail
python -m pip check 2>&1 | tee "$rlEnvironmentRecords/dependency-check.log"
python -m pip freeze > "$rlEnvironmentRecords/requirements-pip-freeze.txt"
python -m pip list --format=freeze > "$rlEnvironmentRecords/requirements-pip-versions.txt"
conda list --explicit > "$rlEnvironmentRecords/conda-explicit-linux-64.txt"
conda env export > "$rlEnvironmentRecords/environment.yml"
nvidia-smi > "$rlEnvironmentRecords/nvidia-smi.txt"
cp /root/autodl-tmp/rl-reports/gpu-save-load-check.log "$rlEnvironmentRecords/"
```

`requirements-pip-freeze.txt` 保留 pip 安装来源信息；`requirements-pip-versions.txt` 仅列发行包名和版本，不含本地构建路径。Conda 显式清单记录 Linux Conda 包，YAML 作为混合环境记录，均不是跨操作系统便携环境。宿主 GPU 驱动由平台提供，不由环境清单或镜像替代。

确认代码和环境位于系统盘，实验输出、模型及经验池另行备份，清理不需要的缓存与登录凭据。关机后通过 AutoDL 的“更多操作 → 保存镜像”保存。新建实例恢复后应重复依赖、CUDA、仿真、模型加载等检查，之后才能记录镜像复用已通过。

## MuJoCo Warp 批量仿真验收

2026 年 11 月 21 日，在 AutoDL RTX 3090（24 GiB，驱动 `595.71.05`）上验收了从 `robosuite_SAC` 克隆的独立环境 `robosuite_mjwarp`。Python 为 3.11.18、PyTorch 为 `2.14.1+cu130`，MuJoCo 为 3.9.0。环境加入 `mujoco-warp==3.9.0` 与 `warp-lang==1.13.0`，安装后 `pip check` 通过。日志显示 Warp 使用 CUDA Toolkit 12.9，宿主驱动报告支持 CUDA 13.2。

验收覆盖 PyTorch CUDA 反向传播，以及 128 个不同初始高度的方块在 `cuda:0` 上各推进 250 个物理子步。方块落地高度均值为 0.02989 米，末步接触条目合计 512。Torch 视图与 Warp 状态数组的设备指针一致。首次运行编译了 Warp 内核。该场景用于验证 GPU 后端和数据互操作，Panda Lift 的任务适配和训练吞吐另行测量。[验收数据](../results/environment_autodl_gpu_result.json)

从 `robosuite_mjwarp_v1` 恢复的 RTX 3080 Ti 实例（12 GiB，驱动 `595.71.05`）通过同一套检查。日志显示复用了 Warp 内核缓存。方块末步平均高度为 0.02989 米，接触条目仍为 512。[镜像恢复验收数据](../results/environment_autodl_gpu_result.json)

该实例也完成了 Panda Lift 固定控制量的物理步进测试。Warp 在 128 环境下达到 177,966 物理子步/秒，CPU 单环境参考为 20,213 物理子步/秒。[测试条件和各档吞吐](../../01_robosuite_Panda_Lift_SAC/README.md#panda-lift-物理步进测速)
