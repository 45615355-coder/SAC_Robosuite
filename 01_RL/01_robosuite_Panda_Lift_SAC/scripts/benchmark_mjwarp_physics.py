"""Time native MuJoCo and batched MuJoCo Warp on a fixed Panda Lift state."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from lift_env import LiftEnv


def benchmark_cpu(model, initial, steps):
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, initial)
    mujoco.mj_step(model, data, nstep=steps)  # Warm up the native solver.
    mujoco.mj_copyData(data, model, initial)
    started = perf_counter()
    mujoco.mj_step(model, data, nstep=steps)
    elapsed = perf_counter() - started
    expected_time = initial.time + steps * model.opt.timestep
    if not (np.isclose(data.time, expected_time) and np.isfinite(data.qpos).all()
            and np.isfinite(data.qvel).all()):
        raise RuntimeError("CPU MuJoCo returned an invalid state")
    return data, elapsed


def benchmark_gpu(model, initial, cpu_final, steps, world_counts):
    import mujoco_warp as mjw
    import warp as wp

    # Warp accumulates simulation time in float32.
    time_increments = np.full(steps + 1, model.opt.timestep, dtype=np.float32)
    time_increments[0] = initial.time
    expected_time = np.cumsum(time_increments)[-1]
    with wp.ScopedDevice("cuda:0"):
        gpu_model = mjw.put_model(model)
        for worlds in world_counts:
            print(f"准备 Warp GPU，{worlds} 个环境", flush=True)
            # Warm up before graph capture, then restore the original state.
            warmup = mjw.put_data(model, initial, nworld=worlds, nconmax=64, njmax=256)
            mjw.step(gpu_model, warmup)
            wp.synchronize_device()
            del warmup
            data = mjw.put_data(model, initial, nworld=worlds, nconmax=64, njmax=256)
            with wp.ScopedCapture() as capture:
                mjw.step(gpu_model, data)
            wp.synchronize_device()

            started = perf_counter()
            for _ in range(steps):
                wp.capture_launch(capture.graph)
            wp.synchronize_device()
            elapsed = perf_counter() - started

            qpos, qvel = data.qpos.numpy(), data.qvel.numpy()
            contacts = int(data.nacon.numpy()[0])
            constraints = int(data.nefc.numpy().max())
            if not (np.allclose(data.time.numpy(), expected_time, rtol=0, atol=1e-5)
                    and np.isfinite(qpos).all() and np.isfinite(qvel).all()):
                raise RuntimeError(f"Warp returned an invalid state with {worlds} worlds")
            if contacts >= data.naconmax or constraints >= data.njmax:
                raise RuntimeError(f"Warp exhausted contact or constraint capacity with {worlds} worlds")
            qpos_delta = float(np.abs(qpos - cpu_final.qpos).max())
            qvel_delta = float(np.abs(qvel - cpu_final.qvel).max())
            print(f"Warp GPU | {worlds} 环境 | {elapsed:.4f} 秒 | "
                  f"{worlds * steps / elapsed:,.0f} 物理子步/秒 | 末步总接触 {contacts} | "
                  f"qpos/qvel 与 CPU 末态最大分量差 {qpos_delta:.3g}/{qvel_delta:.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs" / "sac_baseline.json")
    parser.add_argument("--steps", type=int, default=250, help="Physics steps per world")
    parser.add_argument("--worlds", type=int, nargs="+", default=[1, 16, 64, 128])
    parser.add_argument("--cpu-only", action="store_true", help="Run the single-world CPU reference only")
    args = parser.parse_args()
    if args.steps < 1 or min(args.worlds) < 1:
        parser.error("--steps and each --worlds value must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    env = LiftEnv(config["env"], seed=config["seed"])
    try:
        # Capture state and actuator controls after one ordinary robosuite action.
        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        model = env.raw.sim.model._model
        initial = env.raw.sim.data._data
        print(f"Panda Lift | seed={config['seed']} | nq={model.nq}, nv={model.nv}, nu={model.nu} | "
              f"dt={model.opt.timestep:g} 秒 | 每环境 {args.steps} 物理子步 | 执行器控制量固定", flush=True)
        cpu_final, elapsed = benchmark_cpu(model, initial, args.steps)
        print(f"MuJoCo CPU | 1 环境 | {elapsed:.4f} 秒 | "
              f"{args.steps / elapsed:,.0f} 物理子步/秒 | 末步接触 {cpu_final.ncon}", flush=True)
        if not args.cpu_only:
            benchmark_gpu(model, initial, cpu_final, args.steps, args.worlds)
    finally:
        env.close()


if __name__ == "__main__":
    main()
