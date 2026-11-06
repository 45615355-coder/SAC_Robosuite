"""Verify Windows SAC integration; 256 steps are not a learning benchmark."""

import json
import time
from pathlib import Path

import numpy as np
import gymnasium as gym
import robosuite
import stable_baselines3
import torch
from robosuite.wrappers import GymWrapper
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


class Float32Observation(gym.ObservationWrapper):
    """Match robosuite's returned observations to its declared float32 space."""

    def observation(self, observation):
        return observation.astype(np.float32)


def make_env():
    return Monitor(Float32Observation(GymWrapper(robosuite.make(
        "Lift", robots="Panda", has_renderer=False,
        has_offscreen_renderer=False, use_camera_obs=False,
        reward_shaping=True, horizon=100,
    ))))


def main():
    project_root = Path(__file__).resolve().parents[1]
    model_dir = project_root / "models"
    result_dir = project_root / "results"
    model_dir.mkdir(exist_ok=True)
    result_dir.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    started = time.perf_counter()
    print("Creating Panda Lift environment", flush=True)
    env = make_env()
    check_env(env, warn=True)
    model = SAC(
        "MlpPolicy", env, device="cpu", seed=42,
        learning_starts=32, buffer_size=1024, batch_size=32,
        train_freq=1, gradient_steps=1,
        policy_kwargs={"net_arch": [64, 64]}, verbose=1,
    )
    before = [p.detach().clone() for p in model.actor.parameters()]
    model.learn(total_timesteps=256)
    changed = any(not torch.equal(a, b) for a, b in zip(before, model.actor.parameters()))
    finite = all(bool(torch.isfinite(p).all()) for p in model.policy.parameters())
    assert model._n_updates > 0 and changed and finite

    obs, _ = env.reset(seed=123)
    expected, _ = model.predict(obs, deterministic=True)
    model_path = model_dir / "sac_panda_smoke.zip"
    model.save(model_path)
    restored = SAC.load(model_path, device="cpu")
    actual, _ = restored.predict(obs, deterministic=True)
    equal = bool(np.allclose(expected, actual, rtol=1e-6, atol=1e-7))
    assert equal
    env.close()

    print("Evaluating reloaded model in a separate environment", flush=True)
    eval_env = make_env()
    eval_env.reset(seed=456)
    rewards, lengths = evaluate_policy(
        restored, eval_env, n_eval_episodes=2, deterministic=True,
        return_episode_rewards=True,
    )
    eval_env.close()
    assert np.isfinite(rewards).all()
    report = {
        "purpose": "Windows integration smoke test, not trained task performance",
        "robosuite": robosuite.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "tested_device": "cpu", "training_steps": model.num_timesteps,
        "gradient_updates": model._n_updates, "actor_parameters_changed": changed,
        "parameters_finite": finite, "save_load_actions_match": equal,
        "evaluation_rewards": rewards, "evaluation_lengths": lengths,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (result_dir / "sac_smoke_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("SAC_WINDOWS_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    main()
