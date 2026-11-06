"""Inspect the installed Lift interface without training or changing package code."""

import json
from pathlib import Path

import numpy as np
import robosuite
from robosuite.wrappers import GymWrapper


def main():
    env = robosuite.make(
        "Lift", robots="Panda", use_camera_obs=False,
        has_renderer=False, has_offscreen_renderer=False,
        reward_shaping=True, reward_scale=1.0,
        control_freq=20, horizon=3, ignore_done=False, seed=42,
    )
    try:
        wrapper = GymWrapper(env)
        flat, _ = wrapper.reset()
        obs = env._get_observations()
        components = [
            {"name": name, "modality": sensor.modality,
             "size": int(np.asarray(obs[name]).size)}
            for name, sensor in env._observables.items()
            if sensor.is_enabled() and sensor.is_active()
        ]
        controller = env.robots[0].part_controllers["right"]
        outcomes = []
        for _ in range(3):
            _, reward, terminated, truncated, info = wrapper.step(np.zeros(env.action_dim))
            outcomes.append({"step": env.timestep, "reward": float(reward),
                             "terminated": bool(terminated), "truncated": bool(truncated),
                             "info": info, "success": bool(env._check_success())})
        report = {
            "robosuite": robosuite.__version__, "wrapper_keys": wrapper.keys,
            "flat_observation_size": int(flat.size), "returned_dtype": str(flat.dtype),
            "declared_dtype": str(wrapper.observation_space.dtype),
            "components": components, "action_low": wrapper.action_space.low.tolist(),
            "action_high": wrapper.action_space.high.tolist(),
            "controller": type(controller).__name__,
            "input_ref_frame": controller.input_ref_frame,
            "goal_update_mode": controller._goal_update_mode,
            "base_rotation_in_world": controller.origin_ori.tolist(),
            "control_freq": env.control_freq, "model_timestep": env.model_timestep,
            "cube_half_size": np.asarray(env.cube.size).tolist(),
            "success_center_height_threshold": float(env.table_offset[2] + 0.04),
            "note": "horizon=3 only checks timeout semantics; it is not a training configuration",
            "timeout_probe": outcomes,
        }
    finally:
        env.close()
    path = Path(__file__).resolve().parents[1] / "results" / "task_interface_snapshot.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
