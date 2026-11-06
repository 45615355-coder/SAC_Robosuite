"""Project interface: observations -> policy actions -> robosuite controller."""

import gymnasium as gym
import numpy as np
import robosuite


class LiftEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 20}
    observation_keys = ("object-state", "robot0_proprio-state")

    def __init__(self, config, seed=42, render=False):
        super().__init__()
        self.config = dict(config)
        self.render_mode = "human" if render else None
        self.raw = self._create(seed)
        obs = self._flatten(self.raw.reset())
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float32)
        low, high = self.raw.action_spec
        self.action_space = gym.spaces.Box(low.astype(np.float32), high.astype(np.float32))
        self._clear_metrics()

    def _create(self, seed):
        return robosuite.make(
            "Lift", robots="Panda", seed=seed,
            use_object_obs=True, use_camera_obs=False,
            has_renderer=self.render_mode == "human", renderer="mjviewer",
            has_offscreen_renderer=False, ignore_done=False, **self.config,
        )

    def _flatten(self, observation):
        return np.concatenate([observation[key] for key in self.observation_keys]).astype(np.float32)

    def _clear_metrics(self):
        self.elapsed_steps = 0
        self.success_steps = 0
        self.success_streak = 0
        self.max_success_streak = 0
        self.first_success_step = -1

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            # Rebuild all objects/samplers so they share the seeded native RNG.
            # GymWrapper.reset(seed) alone does not seed robosuite's Generator.
            self.raw.close()
            self.raw = self._create(int(seed))
            self.action_space.seed(seed)
        observation = self.raw.reset()
        self._clear_metrics()
        return self._flatten(observation), {}

    def step(self, action):
        observation, reward, done, _ = self.raw.step(np.asarray(action, dtype=np.float32))
        self.elapsed_steps += 1
        success = bool(self.raw._check_success())
        self.success_steps += int(success)
        self.success_streak = self.success_streak + 1 if success else 0
        self.max_success_streak = max(self.max_success_streak, self.success_streak)
        if success and self.first_success_step < 0:
            self.first_success_step = self.elapsed_steps
        info = {
            "is_success": success,
            "episode_success": self.success_steps > 0,
            "final_success": success,
            "first_success_step": self.first_success_step,
            "success_fraction": self.success_steps / self.elapsed_steps,
            "max_success_streak_seconds": self.max_success_streak / self.raw.control_freq,
        }
        # Native Lift has no natural terminal condition; done is its horizon.
        # Keep success nonterminal, and let SB3 bootstrap across time limits.
        return self._flatten(observation), float(reward), False, bool(done), info

    def render(self):
        self.raw.render()

    def close(self):
        self.raw.close()
