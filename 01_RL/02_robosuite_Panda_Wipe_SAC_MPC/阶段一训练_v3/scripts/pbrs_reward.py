"""Replace only native static reach with bounded potential-based shaping.

Truth is read on the reward side only. No change to observations, native reward
calls, contact/press components, dynamics, rendering or termination conditions.
"""
import math

import gymnasium as gym
import numpy as np

from reward_components import NativeRewardObserver, NATIVE_REWARD_SHA256

PBRS_SETTINGS = {
    'potential': 'native_remaining_centroid_proximity',
    'gamma': 0.99,
    'coefficient': 0.25,
    'native_reward_source_sha256': NATIVE_REWARD_SHA256,
    'sum_atol': 1e-6,
    'sum_rtol': 1e-5,
    'terminal_potential': 0.0,
    'truncate_potential': 'preserve',
}


def validate_pbrs_config(environment):
    if environment.get('pbrs_reward') != PBRS_SETTINGS:
        raise ValueError('PBRS r1 requires the complete frozen PBRS settings; use a new revision for changes')
    if not environment['env']['reward_shaping'] or environment['env']['reward_scale'] != 1.0:
        raise ValueError('PBRS requires archived dense reward and reward_scale=1.0')
    if environment['task_horizon'] != 500:
        raise ValueError('PBRS r1 safety-scale bound is checked for task_horizon=500')


def proximity_potential(raw):
    """Phi(s) in [0,1], from the same state-only centroid distance as native reach."""
    if len(raw.wiped_markers) == raw.num_markers:
        return 0.0
    distance = float(np.linalg.norm(raw._get_wipe_information()[2]))
    beta = float(raw.distance_th_multiplier)
    if not math.isfinite(distance) or not math.isfinite(beta) or beta <= 0:
        raise ValueError('Nonfinite distance or invalid native distance multiplier')
    value = float(1.0 - np.tanh(beta*distance))
    if not 0.0 <= value <= 1.0:
        raise ValueError('Potential outside its declared bounds')
    return value


def potential_delta(phi_before, phi_after, gamma, k, *, terminated=False):
    """Natural terminals are absorbing; a time-limit truncation is not a terminal."""
    if not (0 <= phi_before <= 1 and 0 <= phi_after <= 1 and 0 < gamma < 1 and math.isfinite(k) and k > 0):
        raise ValueError('Invalid potential, discount or scale')
    effective = 0.0 if terminated else phi_after
    return float(k*(gamma*effective-phi_before))


def scale_audit(raw, config, horizon):
    scale = float(raw.reward_scale*raw.reward_normalization_factor if raw.reward_scale else 1.)
    k = float(config['coefficient']*raw.distance_multiplier*scale)
    wipe, complete = float(raw.unit_wiped_reward*scale), float(raw.task_complete_reward*scale)
    penalty = float(raw.arm_limit_collision_penalty*scale)
    safe_sum_lower_bound = -k*(1+(horizon-1)*(1-config['gamma']))
    if not (math.isfinite(k) and 0 < k < wipe and k < complete and penalty < safe_sum_lower_bound):
        raise ValueError('PBRS scale would dominate a wipe/completion or violate the safe-stall return bound')
    return dict(native_scale=scale,k=k,one_marker_reward=wipe,completion_reward=complete,
                collision_limit_penalty=penalty,native_reach_max=raw.distance_multiplier*scale,
                pbrs_min=-k,pbrs_max=config['gamma']*k,
                one_marker_plus_worst_pbrs=wipe-k,
                safe_500_step_shaping_lower_bound=safe_sum_lower_bound,
                unsafe_immediate_total_upper_bound=penalty)


class PBRSRewardWrapper(gym.Wrapper):
    def __init__(self, env, config):
        super().__init__(env)
        self.reward_config = config
        self.observer = None
        self.native_return = self.corrected_return = 0.0
        self.audit = None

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
        raw = self.adapter.raw
        self.audit = scale_audit(raw, self.reward_config, self.osc.config['task_horizon'])
        self.observer = NativeRewardObserver(raw, self.reward_config)
        self.native_return = self.corrected_return = 0.0
        info['pbrs_initial_potential'] = proximity_potential(raw)
        info['pbrs_scale_audit'] = dict(self.audit)
        return obs, info

    def step(self, action):
        if self.observer is None:
            raise RuntimeError('reset() must precede PBRS task steps')
        phi_before = proximity_potential(self.adapter.raw)
        calls = self.observer.calls
        obs, native, terminated, truncated, info = self.env.step(action)
        if self.observer.calls != calls+1 or float(native) != self.observer.last['native_reward']:
            raise RuntimeError('PBRS requires exactly one unmodified native reward call per task step')
        row = self.observer.last
        if bool(terminated) != bool(row['complete'] or row['unsafe']):
            raise RuntimeError('Native reward and natural termination disagree')
        phi_after = proximity_potential(self.adapter.raw)
        gamma, k = self.reward_config['gamma'], self.audit['k']
        shaping = potential_delta(phi_before, phi_after, gamma, k, terminated=terminated)
        corrected_parts = dict(row['parts'])
        native_reach = corrected_parts['reach']
        corrected_parts['reach'] = shaping
        corrected = float(native-native_reach+shaping)
        error = math.fsum(corrected_parts.values())-corrected
        if not math.isfinite(corrected) or abs(error)>self.reward_config['sum_atol']+self.reward_config['sum_rtol']*abs(corrected):
            raise RuntimeError('PBRS reward conservation failed')
        self.native_return += native
        self.corrected_return += corrected
        info.update(reward_native=float(native),reward_corrected=corrected,
                    reward_distance_native=native_reach,reward_distance_pbrs=shaping,
                    reward_pbrs_phi_before=phi_before,reward_pbrs_phi_after_state=phi_after,
                    reward_pbrs_phi_after_effective=0.0 if terminated else phi_after,
                    reward_pbrs_absorbing=bool(terminated),reward_pbrs_gamma=gamma,reward_pbrs_k=k,
                    reward_components_native=row['parts'],reward_components_corrected=corrected_parts,
                    reward_component_sum_error=row['sum_error'],reward_corrected_component_sum_error=error,
                    cumulative_return_native=self.native_return,cumulative_return_corrected=self.corrected_return,
                    cumulative_return=self.corrected_return)
        return obs, corrected, terminated, truncated, info

    def render(self): return self.env.render()

    def close(self):
        if self.observer is not None:
            self.observer.close()
            self.observer = None
        return self.env.close()
