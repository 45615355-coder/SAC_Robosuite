#!/usr/bin/env bash
# Source this file in a Bash terminal; no activation or training is performed.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf '请从仓库根目录执行：source 01_RL/platform_checks/ubuntu_env.sh\n' >&2
    exit 2
fi

rlRoot="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
rlPython="$rlRoot/.venv-robosuite/bin/python"
rlProject="$rlRoot/01_RL/01_robosuite_Panda_Lift_SAC"
if [[ ! -x "$rlPython" ]]; then
    printf '尚未建立 Linux 项目环境，请先按 Ubuntu 部署说明安装。\n' >&2
    return 1
fi

# Changes apply only to this terminal and its child processes.
# Keep PATH, the system interpreter and existing Conda environments unchanged.
export PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$rlRoot/.cache"
export PIP_CACHE_DIR="$rlRoot/.cache/pip"
export CONDA_PKGS_DIRS="$rlRoot/.cache/conda/pkgs"
export CONDA_REGISTER_ENVS=false
export TMPDIR="$rlRoot/.cache/tmp"
export MPLCONFIGDIR="$rlRoot/.cache/matplotlib"
export NUMBA_CACHE_DIR="$rlRoot/.cache/numba"
mkdir -p -- "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$TMPDIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
printf '项目解释器：%s\n' "$rlPython"
