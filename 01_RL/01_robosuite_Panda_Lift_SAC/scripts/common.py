"""Configuration, paths and independent policy evaluation shared by entry points."""

import csv
import json
import logging
import platform
import time
from pathlib import Path

import numpy as np
import robosuite
import stable_baselines3
import torch

from lift_env import LiftEnv
from robosuite.utils.log_utils import ROBOSUITE_DEFAULT_LOGGER


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sac_baseline.json"
METRIC_KEYS = (
    "episode_success", "final_success", "first_success_step",
    "success_fraction", "max_success_streak_seconds",
)


def configure_console():
    """Suppress repeated environment INFO messages; keep warnings and errors."""
    ROBOSUITE_DEFAULT_LOGGER.setLevel(logging.WARNING)


def read_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def append_csv(path, row):
    path = Path(path)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def versions():
    return {
        "python": platform.python_version(), "robosuite": robosuite.__version__,
        "stable_baselines3": stable_baselines3.__version__, "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(), "torch_cuda_build": torch.version.cuda,
    }


def config_for_model(model_path, config_path=None):
    if config_path is None:
        config_path = PROJECT_ROOT / "logs" / Path(model_path).resolve().parent.name / "config.json"
    return read_config(config_path)


def evaluate(model, env, seeds, render=False):
    """Every checkpoint uses the same explicit evaluation seed list."""
    seeds = list(seeds)
    print(f'[评估] 正在评估，共 {len(seeds)} 轮，每轮最多 {env.raw.horizon} 步', flush=True)
    rows = []
    for episode, seed in enumerate(seeds, start=1):
        episode_started = time.perf_counter()
        observation, _ = env.reset(seed=int(seed))
        total_reward = 0.0
        steps = 0
        while True:
            started = time.perf_counter()
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            if render:
                env.render()
                handle = env.raw.viewer.viewer
                if handle is not None and not handle.is_running():
                    raise KeyboardInterrupt("Viewer closed")
                time.sleep(max(0.0, 1.0 / env.raw.control_freq - (time.perf_counter() - started)))
            if terminated or truncated:
                break
        rows.append({"seed": int(seed), "return": total_reward, "length": steps,
                     **{key: info[key] for key in METRIC_KEYS}})
        print(f'[评估] 已评估 {episode}/{len(seeds)}，本轮执行 {steps} 步，回报={total_reward:.3f}，'
              f'曾成功={info["episode_success"]}，耗时={time.perf_counter() - episode_started:.1f}秒',
              flush=True)
    summary = {
        "episodes": len(rows),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "std_return": float(np.std([r["return"] for r in rows])),
        "success_rate": float(np.mean([r["episode_success"] for r in rows])),
        "final_success_rate": float(np.mean([r["final_success"] for r in rows])),
        "mean_success_fraction": float(np.mean([r["success_fraction"] for r in rows])),
        "mean_max_success_streak_seconds": float(np.mean([r["max_success_streak_seconds"] for r in rows])),
    }
    return summary, rows


def make_eval_env(config, render=False):
    return LiftEnv(config["env"], seed=config["evaluation"]["seed_start"], render=render)
