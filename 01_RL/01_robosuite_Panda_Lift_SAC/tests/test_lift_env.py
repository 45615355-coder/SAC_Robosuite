"""Check task semantics on real MuJoCo, without policy training."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lift_env import LiftEnv
from train import ExperimentCallback, make_training_env


class ParallelSamplingTests(unittest.TestCase):
    def test_four_workers_store_all_transitions_before_interrupt(self):
        class StopAfterTwoBatches(ExperimentCallback):
            def _on_step(self):
                if self.num_timesteps == 8:
                    self.request_stop(None, None)
                return True

        config = {"seed": 42, "n_envs": 4, "env": {"horizon": 2}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            env = make_training_env(config, path)
            try:
                model = SAC("MlpPolicy", env, seed=42, device="cpu", buffer_size=8,
                            learning_starts=8, train_freq=1, gradient_steps=4,
                            policy_kwargs={"net_arch": [8]})
                callback = StopAfterTwoBatches(config, None, path, path)
                model._setup_learn(total_timesteps=8, callback=callback)
                self.assertEqual(model._last_obs.shape, (4, 60))
                self.assertEqual(len(np.unique(model._last_obs, axis=0)), 4)

                rollout_args = (env, callback, model.train_freq, model.replay_buffer)
                rollout = model.collect_rollouts(*rollout_args, learning_starts=8)
                self.assertEqual(rollout.episode_timesteps, 4)
                with self.assertRaises(KeyboardInterrupt):
                    model.collect_rollouts(*rollout_args, learning_starts=8)

                replay = model.replay_buffer
                self.assertEqual(model.num_timesteps, 8)
                self.assertEqual(model._n_updates, 0)
                self.assertEqual(replay.size() * replay.n_envs, 8)
                np.testing.assert_array_equal(replay.timeouts, [[0, 0, 0, 0], [1, 1, 1, 1]])
                self.assertEqual(len(list(path.glob("train_*.monitor.csv"))), 4)
            finally:
                env.close()


class LiftInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.env = LiftEnv({"horizon": 3, "control_freq": 20,
                            "reward_shaping": True, "reward_scale": 1.0,
                            "hard_reset": True}, seed=42)

    def tearDown(self):
        self.env.close()

    def test_sb3_contract_and_timeout(self):
        check_env(self.env, warn=True)
        observation, _ = self.env.reset(seed=42)
        self.assertEqual(observation.shape, (60,))
        self.assertEqual(observation.dtype, np.float32)
        self.assertEqual(self.env.action_space.shape, (7,))
        for step in range(3):
            _, _, terminated, truncated, info = self.env.step(np.zeros(7))
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 2)
        self.assertFalse(info["episode_success"])
        self.assertEqual(info["first_success_step"], -1)

    def test_explicit_seed_repeats_initial_state_and_trajectory(self):
        action = np.array([0.1, -0.1, 0.1, 0, 0, 0, -1], dtype=np.float32)
        start_a, _ = self.env.reset(seed=123)
        next_a = self.env.step(action)[0]
        start_b, _ = self.env.reset(seed=123)
        next_b = self.env.step(action)[0]
        np.testing.assert_array_equal(start_a, start_b)
        np.testing.assert_array_equal(next_a, next_b)
        different, _ = self.env.reset(seed=124)
        self.assertFalse(np.array_equal(start_a, different))

    def test_success_does_not_end_episode_and_is_remembered(self):
        self.env.reset(seed=42)
        raw = self.env.raw
        start, end = raw.sim.model.get_joint_qpos_addr(raw.cube.joints[0])
        cube_pose = raw.sim.data.qpos[start:end].copy()
        cube_pose[2] = 1.1
        raw.sim.data.set_joint_qpos(raw.cube.joints[0], cube_pose)
        raw.sim.forward()
        _, reward, terminated, truncated, info = self.env.step(np.zeros(7))
        self.assertEqual(reward, 1.0)
        self.assertFalse(terminated or truncated)
        self.assertTrue(info["episode_success"])
        cube_pose[2] = raw.table_offset[2] + raw.cube.size[2] + 0.002
        raw.sim.data.set_joint_qpos(raw.cube.joints[0], cube_pose)
        raw.sim.forward()
        _, _, _, _, info = self.env.step(np.zeros(7))
        self.assertFalse(info["is_success"])
        self.assertTrue(info["episode_success"])
        self.assertEqual(info["first_success_step"], 1)
        self.assertEqual(info["max_success_streak_seconds"], 0.05)


if __name__ == "__main__":
    unittest.main()
