#!/usr/bin/env bash
set -euo pipefail
probeGroup="${1:?group seed100 or seed42 required}"
probeBase="${2:?absolute data-disk output parent required}"
probePython="${3:?absolute CUDA Python executable required}"
probeTools="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
case "$probeGroup" in seed100|seed42) ;; *) printf 'Only seed100 or seed42 accepted\n' >&2; exit 2;; esac
[[ "$probeBase" = /* && "$probePython" = /* ]] || { printf 'Use absolute output and interpreter paths\n' >&2; exit 2; }
[[ ! -e "$probeBase/$probeGroup" && ! -e "$probeBase/$probeGroup.terminal.log" ]] || { printf 'Existing group output/log refused\n' >&2; exit 2; }
mkdir -p -- "$probeBase"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$probeBase/.cache" MPLCONFIGDIR="$probeBase/.cache/matplotlib" TMPDIR="$probeBase/.cache/tmp"
mkdir -p -- "$TMPDIR" "$MPLCONFIGDIR"
"$probePython" -u "$probeTools/run_cloud_screen.py" --group "$probeGroup" --require-cuda --require-nvidia-egl --output "$probeBase/$probeGroup" 2>&1 | tee "$probeBase/$probeGroup.terminal.log"
