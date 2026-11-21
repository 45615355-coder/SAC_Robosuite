# Ubuntu 局部环境

本项目使用仓库内的 `.venv-robosuite/` 作为 Linux 环境前缀，由已有 Conda 安装 Python 3.11，再用该解释器安装项目依赖。它是 Conda 前缀环境，不是 Windows 虚拟环境的副本，也不需要运行 `bin/activate`。

Python 包安装到该前缀；下载缓存、编译临时目录、Matplotlib 和 Numba 缓存放在仓库内的 `.cache/`。不修改系统 Python、Conda base、其他项目环境、驱动或系统包。环境与缓存均不纳入 Git。OpenGL 和窗口仍使用本机已有的图形系统，不能由 Python 环境替代。

## 日常使用

在仓库根目录的 Bash 终端执行：

```bash
source 01_RL/platform_checks/ubuntu_env.sh
"$rlPython" -m pip check
```

`source` 设置当前终端内的 `rlRoot`、`rlPython`、`rlProject` 和缓存变量，关闭终端后失效，不改写 shell 启动文件或 `PATH`。`PYTHONNOUSERSITE=1` 禁止加载用户级 Python 包。以后调用本项目时使用 `"$rlPython"`，裸 `python`、`python3` 仍可能指向原来的解释器。

脚本不安装依赖、不打开窗口、不训练，也不设置全局 `MUJOCO_GL`。详细命令见 [Panda Lift 使用说明](../../01_robosuite_Panda_Lift_SAC/使用说明.md#ubuntu-bash-命令)。

## 在新目录重建

仅在目标目录尚无 `.venv-robosuite/` 时执行；已有环境无需重复创建。需已安装可用的 Conda，并已同意下载依赖。Windows 的环境应保留在 Windows 副本中，不能覆盖 Linux 环境。

以下命令从仓库根目录执行：

```bash
export CONDA_PKGS_DIRS="$PWD/.cache/conda/pkgs"
export CONDA_REGISTER_ENVS=false
export XDG_CACHE_HOME="$PWD/.cache"
export TMPDIR="$PWD/.cache/tmp"
export PYTHONNOUSERSITE=1
mkdir -p "$CONDA_PKGS_DIRS" "$TMPDIR" "$PWD/.cache/pip"

conda create --prefix "$PWD/.venv-robosuite" --no-default-packages \
  --override-channels --channel https://conda.anaconda.org/conda-forge \
  python=3.11 pip --yes

source 01_RL/platform_checks/ubuntu_env.sh
"$rlPython" -m pip --isolated --cache-dir "$PIP_CACHE_DIR" install \
  --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.14.1+cpu'
"$rlPython" -m pip --isolated --cache-dir "$PIP_CACHE_DIR" install \
  --only-binary=:all: --no-binary=evdev --index-url https://pypi.org/simple \
  -r 01_RL/platform_checks/requirements-ubuntu-cpu.txt
"$rlPython" -m pip check
```

环境创建明确指定前缀，不更新 base；`CONDA_REGISTER_ENVS=false` 避免在用户环境列表中注册该前缀。`--no-default-packages` 避免带入 Conda 配置中的默认包，`--override-channels` 限定本次解释器下载来源。Python 3.11 的补丁版本可能随 Conda 包源变化，实际验收版本记录在报告中。

CPU 版 PyTorch 单独从官方 CPU 索引安装，其余包从 PyPI 安装。`requirements-ubuntu-cpu.txt` 是 Linux 实测快照，不是 Windows 快照改名。`evdev` 是 Linux 下 pynput 的依赖，需要使用本机已有编译器、Python 头文件和 Linux 输入头文件编译小型扩展；构建临时文件仍在项目内。其余包要求预编译发行包，遇到缺包或冲突应先报告，不自动改系统或换核心版本。

## 不训练的验收

```bash
source 01_RL/platform_checks/ubuntu_env.sh
"$rlPython" -m unittest discover -s "$rlProject/tests" -v

runId='20261108_004904_420106'
rlBest="$rlProject/models/$runId/best_model.zip"
"$rlPython" -u "$rlProject/scripts/evaluate.py" \
  --model "$rlBest" --episodes 1 --seed-start 10043
"$rlPython" -u "$rlProject/scripts/play.py" \
  --model "$rlBest" --episodes 1 --seed-start 10043
```

上述固定运行编号仅适用于保留了对应本地模型、日志配置的副本；公开仓库不含这些产物。其他模型的路径需替换为实际运行编号。测试、评估和回放不更新模型；不得用 `train.py` 的短程配置代替不训练验收。

`--model` 必填；此处 `--episodes 1` 为 1 回合，评估省略时为 10 回合、回放省略时为 3 回合；`--seed-start 10043` 固定对照场景，评估省略时为 20042、回放省略时为 30042。省略 `--config` 会读取模型对应的 `logs/RUN_ID/config.json`。每轮长度取该配置，当前基线是 1000 步。评估写入新的 `results/RUN_ID/eval_时间戳/`，回放不自动保存视频。

无窗口评估、离屏图像和原生窗口是不同检查；没有可用桌面时不能声称窗口已通过。CPU 版 PyTorch 的 `torch.cuda.is_available()` 为 False 是预期结果，不能据此判断系统 NVIDIA 驱动是否正常。CUDA 网络计算与 MuJoCo 物理采样分别验证。

## 实测结果

[Ubuntu CPU 验收报告](../results/environment_ubuntu_cpu_result.json) 记录 Python 3.11.18、8 项核心依赖的实际版本、6 项测试、模型和 200000 条经验的加载结果。核心依赖版本与 Windows 相同；Python 补丁版本和部分间接依赖不同，报告逐项记录差异，不能把两端称为逐包完全相同。

590000 步模型在 seed=10043 的 1000 步无窗口评估回报为 973.7031342528215，结束仍成功，最长连续成功 48.15 秒；Windows 参考回报为 973.7031351815581，绝对差约 9.29×10⁻⁷。离屏图像为 240×320×3。原生窗口单独完成 100 步已有策略回放、检查窗口运行状态并由程序关闭；完整窗口回放尝试提前结束，尚未完成 1000 步窗口回放。

上述验收不训练、不更新模型；原模型及经验池与来源的哈希仍一致。现有 Conda base 和 4 个其他环境的包历史未发生变化。跨系统续训、CUDA 网络计算、长期训练稳定性和新场景泛化均未因此得到验证。
