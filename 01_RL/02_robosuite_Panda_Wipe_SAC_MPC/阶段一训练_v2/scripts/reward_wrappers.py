"""Reward-only revision outside the unchanged v2 observation Wrapper."""
import math

import gymnasium as gym

from reward_components import NativeRewardObserver, STATIC_COMPONENTS


def correct_stall_reward(native_reward, parts, no_progress_steps, config, *, progress=False, complete=False, unsafe=False):
    """Remove only positive static parts; never add an elapsed-time penalty."""
    active = no_progress_steps >= config['no_progress_steps'] and not (progress or complete or unsafe)
    corrected_parts = dict(parts)
    if active:
        for key in STATIC_COMPONENTS:
            corrected_parts[key] = min(parts[key], 0.)
    removed = math.fsum(parts[key]-corrected_parts[key] for key in STATIC_COMPONENTS)
    corrected = float(native_reward-removed)
    return corrected, corrected_parts, removed, active


class StallRewardWrapper(gym.Wrapper):
    """The enclosed RGB/force/state path is unchanged; truth is reward-only."""
    def __init__(self, env, config):
        super().__init__(env)
        self.reward_config = config
        self.observer = None
        self.no_progress_steps = 0
        self.native_return = self.corrected_return = 0.

    # Gymnasium does not automatically forward arbitrary attributes.
    @property
    def adapter(self): return self.env.adapter

    @property
    def osc(self): return self.env.osc

    @property
    def vision(self): return self.env.vision

    @property
    def last_vision(self): return self.env.last_vision

    @property
    def initial_vision(self): return self.env.initial_vision

    @property
    def task_steps(self): return self.env.task_steps

    @property
    def config(self): return self.env.config

    @property
    def last_position(self): return self.env.last_position

    def reset(self, **kwargs):
        if self.observer is not None:
            self.observer.close()
            self.observer = None
        obs, info = self.env.reset(**kwargs)
        self.observer = NativeRewardObserver(self.adapter.raw, self.reward_config)
        self.no_progress_steps = 0
        self.native_return = self.corrected_return = 0.
        return obs, info

    def step(self, action):
        if self.observer is None:
            raise RuntimeError('reset() must precede reward-corrected task steps')
        previous_calls = self.observer.calls
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.observer.calls != previous_calls+1:
            raise RuntimeError('Expected exactly one native reward call per task step')
        row = self.observer.last
        if float(reward) != row['native_reward']:
            raise RuntimeError('Enclosed environment changed the native reward')
        progress = row['new_markers'] > 0
        self.no_progress_steps = 0 if progress else self.no_progress_steps+1
        corrected, parts, removed, active = correct_stall_reward(
            reward, row['parts'], self.no_progress_steps, self.reward_config,
            progress=progress, complete=row['complete'], unsafe=row['unsafe'])
        self.native_return += reward
        self.corrected_return += corrected
        info.update(reward_native=float(reward), reward_corrected=corrected,
                    reward_static_removed=removed, reward_stall_active=active,
                    reward_no_progress_steps=self.no_progress_steps,
                    reward_components_native=row['parts'], reward_components_corrected=parts,
                    reward_component_sum_error=row['sum_error'],
                    cumulative_return_native=self.native_return,
                    cumulative_return_corrected=self.corrected_return,
                    cumulative_return=self.corrected_return)
        return obs, corrected, terminated, truncated, info

    def render(self): return self.env.render()

    def close(self):
        if self.observer is not None:
            self.observer.close()
            self.observer = None
        return self.env.close()
