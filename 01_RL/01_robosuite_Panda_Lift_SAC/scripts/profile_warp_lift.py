"""Time Warp Lift rollouts and SAC updates in a short, isolated run."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from common import configure_console, read_config
from lift_warp_env import WarpLiftVecEnv


class Timing(BaseCallback):
    def __init__(self, warmup_steps):
        super().__init__()
        self.warmup_steps = warmup_steps
        self.started = None
        self.wall = defaultdict(float)
        self.cuda = defaultdict(list)

    def _on_rollout_start(self):
        if self.started is None and self.num_timesteps >= self.warmup_steps:
            torch.cuda.synchronize()
            self.started = perf_counter()

    def _on_step(self):
        return True

    def wall_time(self, label, fn, *, synchronize=False):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if self.started is None:
                return fn(*args, **kwargs)
            started = perf_counter()
            result = fn(*args, **kwargs)
            if synchronize:
                torch.cuda.synchronize()
            self.wall[label] += perf_counter() - started
            return result

        return wrapped

    def cuda_time(self, label, fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if self.started is None:
                return fn(*args, **kwargs)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = fn(*args, **kwargs)
            end.record()
            stage = label(*args, **kwargs) if callable(label) else label
            self.cuda[stage].append((start, end))
            return result

        return wrapped


def check_graph_rollout(config):
    # Two short episodes exercise both replay and capture after model rebuild.
    horizon = 4
    rng = np.random.default_rng(config["seed"])
    actions = rng.uniform(-0.2, 0.2, size=(2 * horizon, config["n_envs"], 7)).astype(np.float32)
    traces = []
    for use_graph in (False, True):
        env = WarpLiftVecEnv(dict(config, warp_cuda_graph=use_graph, env=dict(config["env"], horizon=horizon)))
        try:
            env.seed(config["seed"])
            observations, rewards, flags = [env.reset()], [], []
            for action in actions:
                obs, reward, done, infos = env.step(action)
                observations.append(obs)
                rewards.append(reward)
                flags.append([(d, info["is_success"]) for d, info in zip(done, infos)])
                if done.all():
                    observations.append(np.stack([info["terminal_observation"] for info in infos]))
                if use_graph and env.elapsed == 2 and set(env._warp_graphs) != {"step1", "step2"}:
                    raise RuntimeError("Both Warp phases should have been captured and replayed")
            traces.append((np.stack(observations), np.stack(rewards), np.array(flags)))
        finally:
            env.close()
    reference, graphed = traces
    np.testing.assert_array_equal(reference[2], graphed[2])
    np.testing.assert_allclose(reference[0], graphed[0], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(reference[1], graphed[1], rtol=1e-4, atol=1e-4)
    print(f"[轨迹核对] 通过 | 观测最大差 {np.max(np.abs(reference[0] - graphed[0])):.6g} | "
          f"奖励最大差 {np.max(np.abs(reference[1] - graphed[1])):.6g} | 两轮超时重置", flush=True)


def profile(config, args):
    timing = Timing(args.warmup_steps)
    mode = "CUDA Graph" if config.get("warp_cuda_graph", False) else "逐次提交"
    print(f"[计时配置] {mode} | {config['n_envs']} 环境，预热 {args.warmup_steps} 步，计时 {args.steps} 步", flush=True)
    with ExitStack() as stack:
        env = WarpLiftVecEnv(config)
        stack.callback(env.close)
        model = SAC.load(args.checkpoint, env=env, device="cuda:0", verbose=0)
        model.learning_starts = min(256, args.warmup_steps - config["n_envs"])
        model.set_logger(configure(folder=None, format_strings=[]))
        for owner, method, label, synchronize in (
            (env, "step_wait", "环境采样（含回合重置）", False),
            (env, "reset", "其中回合重置", True),
            (model, "train", "SAC 更新", True),
        ):
            stack.enter_context(patch.object(owner, method, timing.wall_time(label, getattr(owner, method),
                                                                            synchronize=synchronize)))
        for owner, method, label in (
            (env, "_warp_step", lambda phase: f"Warp {phase}"),
            (env.mjw, "jac", "Warp 雅可比"),
            (env.controller, "control", "Torch OSC 求解"),
        ):
            stack.enter_context(patch.object(owner, method, timing.cuda_time(label, getattr(owner, method))))

        model.learn(total_timesteps=args.warmup_steps + args.steps, callback=timing)
        torch.cuda.synchronize()
        if timing.started is None:
            raise RuntimeError("The measured segment did not start")
        elapsed = perf_counter() - timing.started
        print(f"[计时结果] {args.steps} 步 | {elapsed:.2f} 秒 | {args.steps / elapsed:.2f} 步/秒", flush=True)
        for label, seconds in timing.wall.items():
            print(f"[实际耗时] {label} | {seconds:.2f} 秒 | {seconds / elapsed:.1%}", flush=True)
        for label, events in timing.cuda.items():
            seconds = sum(start.elapsed_time(end) for start, end in events) / 1000
            print(f"[CUDA 流计时] {label} | {seconds:.2f} 秒 | {len(events)} 次", flush=True)
        return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Saved Warp training configuration")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Use this SAC checkpoint as the starting policy")
    parser.add_argument("--warmup-steps", type=int, default=512, help="Unmeasured aggregate interaction steps")
    parser.add_argument("--steps", type=int, default=512, help="Measured aggregate interaction steps")
    parser.add_argument("--compare-warp-graphs", action="store_true", help="Check rollout parity and time both launch modes")
    args = parser.parse_args()
    config = read_config(args.config)
    n_envs = config["n_envs"]
    if config.get("physics_backend") != "warp" or config["sac"]["train_freq"] != 1:
        parser.error("Use a Warp configuration with one vector step per rollout")
    if any(steps <= 0 or steps % n_envs for steps in (args.warmup_steps, args.steps)):
        parser.error("Warmup and measured steps must be positive multiples of the environment count")
    if args.warmup_steps < 2 * n_envs:
        parser.error("Use at least two vector steps of warmup to exercise SAC before timing")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    configure_console()
    torch.set_num_threads(config["torch_threads"])
    if args.compare_warp_graphs:
        check_graph_rollout(config)
        eager = profile(dict(config, warp_cuda_graph=False), args)
        graphed = profile(dict(config, warp_cuda_graph=True), args)
        print(f"[对照结果] 逐次提交 {args.steps / eager:.2f} 步/秒 | CUDA Graph {args.steps / graphed:.2f} 步/秒 | "
              f"吞吐比 {eager / graphed:.3f}", flush=True)
    else:
        profile(config, args)


if __name__ == "__main__":
    main()
