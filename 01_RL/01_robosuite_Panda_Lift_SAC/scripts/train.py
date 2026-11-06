"""Train a SAC policy and preserve configuration, metrics and checkpoints."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from common import (
    DEFAULT_CONFIG, METRIC_KEYS, PROJECT_ROOT, append_csv, config_for_model,
    evaluate, make_eval_env, read_config, versions, write_json,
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

    def run_evaluation(self):
        settings = self.config["evaluation"]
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
        print(f"Evaluation at {self.num_timesteps}: success={summary['success_rate']:.1%}, "
              f"final={summary['final_success_rate']:.1%}, return={summary['mean_return']:.3f}", flush=True)

    def _on_training_start(self):
        self.run_evaluation()

    def _on_step(self):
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
        if self.evaluated_at != self.num_timesteps:
            self.run_evaluation()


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
    env = Monitor(LiftEnv(config["env"], seed=config["seed"]),
                  filename=str(log_dir / "train"), info_keywords=METRIC_KEYS)
    eval_env = make_eval_env(config)
    try:
        if args.resume:
            model = SAC.load(args.resume, env=env, device=config["device"])
            model.load_replay_buffer(args.resume.resolve().parent / "replay_buffer.pkl")
        else:
            model = SAC("MlpPolicy", env, seed=config["seed"], device=config["device"],
                        verbose=1, **config["sac"])
        model.set_logger(configure(str(log_dir), ["stdout", "csv"]))
        before = [p.detach().clone() for p in model.actor.parameters()]
        previous_updates = model._n_updates
        previous_steps = model.num_timesteps
        callback = ExperimentCallback(config, eval_env, model_dir, result_dir)
        print(f"RUN_ID={run_id}\nPurpose: {config['purpose']}", flush=True)
        started = time.perf_counter()
        interrupted = False
        try:
            model.learn(total_timesteps=config["total_timesteps"], callback=callback,
                        log_interval=1, reset_num_timesteps=args.resume is None)
        except KeyboardInterrupt:
            interrupted = True
            print("Interrupted; saving current model and replay buffer.", flush=True)
        model.save(model_dir / "final_model.zip")
        if config["save_replay_buffer"]:
            model.save_replay_buffer(model_dir / "replay_buffer.pkl")
        model.logger.dump(step=model.num_timesteps)
        elapsed = time.perf_counter() - started
        report = {
            "run_id": run_id, "purpose": config["purpose"], "interrupted": interrupted,
            "device": str(model.device), "total_timesteps": model.num_timesteps,
            "steps_this_run": model.num_timesteps - previous_steps,
            "gradient_updates_this_run": model._n_updates - previous_updates,
            "actor_parameters_changed": any(not torch.equal(a, b) for a, b in zip(before, model.actor.parameters())),
            "parameters_finite": all(bool(torch.isfinite(p).all()) for p in model.policy.parameters()),
            "seconds_including_evaluation": elapsed,
            "training_steps_per_wall_second": (model.num_timesteps - previous_steps) / elapsed,
            "replay_timeouts": int(model.replay_buffer.timeouts[:model.replay_buffer.size()].sum()),
        }
        write_json(result_dir / "training_summary.json", report)
        print(f"Saved {model_dir / 'final_model.zip'}", flush=True)
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
