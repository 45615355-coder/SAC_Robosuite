"""Train a SAC policy and preserve configuration, metrics and checkpoints."""

import argparse
import signal
import time
from contextlib import ExitStack
from datetime import datetime
from functools import partial
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from common import (
    DEFAULT_CONFIG, METRIC_KEYS, PROJECT_ROOT, append_csv, config_for_model,
    configure_console, evaluate, make_eval_env, read_config, versions, write_json,
)
from lift_env import LiftEnv


class ExperimentCallback(BaseCallback):
    def __init__(self, config, eval_env, model_dir, result_dir):
        super().__init__()
        self.config = config
        self.eval_env = eval_env
        self.model_dir = model_dir
        self.result_dir = result_dir
        self.best = None
        self.evaluated_at = -1
        self.stop_requested = False

    def request_stop(self, _signum, _frame):
        self.stop_requested = True

    def _on_rollout_end(self):
        # SB3 calls _on_step before it writes the current batch to replay.
        if self.stop_requested:
            raise KeyboardInterrupt

    def run_evaluation(self, stage="定期评估"):
        settings = self.config["evaluation"]
        print(f'[{stage}] 当前累计训练步数={self.num_timesteps}', flush=True)
        seeds = range(settings["seed_start"], settings["seed_start"] + settings["episodes"])
        summary, rows = evaluate(self.model, self.eval_env, seeds)
        append_csv(self.result_dir / "evaluations.csv", {"timesteps": self.num_timesteps, **summary})
        for row in rows:
            append_csv(self.result_dir / "evaluation_episodes.csv", {"timesteps": self.num_timesteps, **row})
        score = (summary["success_rate"], summary["final_success_rate"], summary["mean_return"])
        if self.best is None or score > self.best:
            self.best = score
            self.model.save(self.model_dir / "best_model.zip")
            write_json(self.result_dir / "best_evaluation.json", {"timesteps": self.num_timesteps, **summary})
        for key, value in summary.items():
            self.logger.record(f"eval/{key}", value)
        self.evaluated_at = self.num_timesteps
        print(f"[评估汇总] 成功率={summary['success_rate']:.1%}，"
              f"结束成功率={summary['final_success_rate']:.1%}，平均回报={summary['mean_return']:.3f}", flush=True)

    def _on_training_start(self):
        self.run_evaluation("训练开始前评估")
        if self.stop_requested:
            raise KeyboardInterrupt
        remaining = self.config["sac"]["learning_starts"] - self.num_timesteps
        if remaining > 0:
            print(f'[阶段] 开始收集经验，还需 {remaining} 步，随后进入策略学习。', flush=True)
        else:
            print('[阶段] 开始策略学习，已达到经验收集阈值。', flush=True)

    def _on_step(self):
        if self.num_timesteps % 5000 < self.config.get("n_envs", 1):
            phase = "收集经验" if self.num_timesteps <= self.config["sac"]["learning_starts"] else "策略学习"
            print(f'[训练/{phase}] 累计交互步数={self.num_timesteps}/{self.model._total_timesteps}，'
                  f'已完成网络更新={self.model._n_updates}次', flush=True)
        for info in self.locals["infos"]:
            if "episode" in info:
                episode = info["episode"]
                for key in ("episode_success", "final_success", "max_success_streak_seconds"):
                    self.logger.record_mean(f"rollout/{key}", float(episode[key]))
        if self.num_timesteps % self.config["evaluation"]["frequency"] == 0:
            self.run_evaluation()
        if self.num_timesteps % self.config["checkpoint_frequency"] == 0:
            self.model.save(self.model_dir / f"checkpoint_{self.num_timesteps}.zip")
        return True

    def _on_training_end(self):
        print(f'[训练完成] 累计交互步数={self.num_timesteps}，'
              f'已完成网络更新={self.model._n_updates}次', flush=True)
        if self.evaluated_at != self.num_timesteps:
            self.run_evaluation("结束评估")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Defaults to sac_baseline.json; resume uses saved config")
    parser.add_argument("--steps", type=int, help="Steps for this invocation; additional steps when resuming")
    parser.add_argument("--resume", type=Path, help="Saved final_model.zip; requires adjacent replay_buffer.pkl")
    args = parser.parse_args()
    if args.resume and args.config:
        parser.error("Resume uses the saved run configuration; do not also pass --config")
    if args.resume and args.resume.name != "final_model.zip":
        parser.error("Resume requires final_model.zip; periodic/best checkpoints have no matching replay buffer")
    config = config_for_model(args.resume, args.config) if args.resume else read_config(args.config or DEFAULT_CONFIG)
    if args.steps is not None:
        config["total_timesteps"] = args.steps
    if config["total_timesteps"] <= 0:
        parser.error("--steps must be positive")
    n_envs = config.get("n_envs", 1)
    if type(n_envs) is not int or n_envs < 1:
        parser.error("n_envs must be a positive integer")
    if n_envs > 1:
        train_freq = config["sac"]["train_freq"]
        if type(train_freq) is not int or train_freq < 1:
            parser.error("Parallel sampling requires a positive integer sac.train_freq (vector steps)")
        if config["total_timesteps"] % (n_envs * train_freq):
            parser.error("Training steps must be a multiple of n_envs * sac.train_freq")
        for name, value in (
            ("sac.buffer_size", config["sac"]["buffer_size"]),
            ("evaluation.frequency", config["evaluation"]["frequency"]),
            ("checkpoint_frequency", config["checkpoint_frequency"]),
        ):
            if type(value) is not int or value <= 0 or value % n_envs:
                parser.error(f"{name} must be a positive multiple of n_envs")
    if config["device"].split(":", 1)[0] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in this Python environment")
    physics_backend = config.get("physics_backend", "mujoco")
    if physics_backend not in {"mujoco", "warp"}:
        parser.error("physics_backend must be mujoco or warp")
    if physics_backend == "warp" and config["device"] not in {"cuda", "cuda:0"}:
        parser.error("Warp Lift uses cuda:0 for physics and requires CUDA SAC on the same device")
    configure_console()
    torch.set_num_threads(config["torch_threads"])
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir = PROJECT_ROOT / "logs" / run_id
    model_dir = PROJECT_ROOT / "models" / run_id
    result_dir = PROJECT_ROOT / "results" / run_id
    for path in (log_dir, model_dir, result_dir):
        path.mkdir(parents=True, exist_ok=False)
    write_json(log_dir / "config.json", config)
    write_json(log_dir / "metadata.json", {
        **versions(), "resume_from": str(args.resume.resolve()) if args.resume else None,
        "run_id": run_id, "note": "Baseline is not a claim of reproducing the old robosuite paper benchmark",
    })
    print(f"RUN_ID={run_id}\nPurpose: {config['purpose']}", flush=True)
    print(f'[初始化] 采样环境={n_envs}，请求训练设备={config["device"]}，'
          f'经验池容量={config["sac"]["buffer_size"]}条；先评估，再采样。', flush=True)
    if physics_backend == "warp":
        print("[初始化] 训练物理=Warp cuda:0，评估物理=原生 MuJoCo CPU", flush=True)
    with ExitStack() as stack:
        env = make_training_env(config, log_dir)
        stack.callback(env.close)
        eval_env = make_eval_env(config)
        stack.callback(eval_env.close)
        if args.resume:
            model = SAC.load(args.resume, env=env, device=config["device"], verbose=0)
            model.load_replay_buffer(args.resume.resolve().parent / "replay_buffer.pkl")
        else:
            model = SAC("MlpPolicy", env, seed=config["seed"], device=config["device"],
                        verbose=0, **config["sac"])
        model.set_logger(configure(str(log_dir), ["csv"]))
        before = [p.detach().clone() for p in model.actor.parameters()]
        previous_updates = model._n_updates
        previous_steps = model.num_timesteps
        callback = ExperimentCallback(config, eval_env, model_dir, result_dir)
        started = time.perf_counter()
        interrupted = False
        previous_sigint = signal.signal(signal.SIGINT, callback.request_stop)
        try:
            model.learn(total_timesteps=config["total_timesteps"], callback=callback,
                        log_interval=1, reset_num_timesteps=args.resume is None)
        except KeyboardInterrupt:
            interrupted = True
            print("Interrupted; saving current model and replay buffer.", flush=True)
            if model.num_timesteps == 0:
                print('[停止] 尚未进入训练交互；保存的是未训练模型。', flush=True)
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
        model.save(model_dir / "final_model.zip")
        if config["save_replay_buffer"]:
            model.save_replay_buffer(model_dir / "replay_buffer.pkl")
        if model.logger.name_to_value:
            model.logger.dump(step=model.num_timesteps)
        elapsed = time.perf_counter() - started
        replay = model.replay_buffer
        report = {
            "run_id": run_id, "purpose": config["purpose"], "interrupted": interrupted,
            "device": str(model.device), "physics_backend": physics_backend,
            "n_envs": model.n_envs, "total_timesteps": model.num_timesteps,
            "steps_this_run": model.num_timesteps - previous_steps,
            "gradient_updates_this_run": model._n_updates - previous_updates,
            "actor_parameters_changed": any(not torch.equal(a, b) for a, b in zip(before, model.actor.parameters())),
            "parameters_finite": all(bool(torch.isfinite(p).all()) for p in model.policy.parameters()),
            "seconds_including_evaluation": elapsed,
            "training_steps_per_wall_second": (model.num_timesteps - previous_steps) / elapsed,
            "replay_capacity_transitions": replay.buffer_size * replay.n_envs,
            "replay_transitions": replay.size() * replay.n_envs,
            "replay_timeouts": int(replay.timeouts[:replay.size()].sum()),
        }
        write_json(result_dir / "training_summary.json", report)
        print(f"Saved {model_dir / 'final_model.zip'}", flush=True)


def make_monitored_env(env_config, seed, monitor_path, *, worker=False):
    if worker:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        configure_console()
        torch.set_num_threads(1)
    return Monitor(LiftEnv(env_config, seed=seed), filename=str(monitor_path), info_keywords=METRIC_KEYS)


def make_training_env(config, log_dir):
    if config.get("physics_backend") == "warp":
        from stable_baselines3.common.vec_env import VecMonitor
        from lift_warp_env import WarpLiftVecEnv

        return VecMonitor(WarpLiftVecEnv(config), filename=str(log_dir / "train"), info_keywords=METRIC_KEYS)
    n_envs = config.get("n_envs", 1)
    if n_envs == 1:
        return make_monitored_env(config["env"], config["seed"], log_dir / "train")
    return SubprocVecEnv([
        partial(make_monitored_env, config["env"], config["seed"] + index,
                log_dir / f"train_{index}", worker=True)
        for index in range(n_envs)
    ], start_method="spawn")


if __name__ == "__main__":
    main()
