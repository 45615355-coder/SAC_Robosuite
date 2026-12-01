"""Read native reward once; reconstruct scaled parts without changing wipe state."""
import hashlib
import inspect
import math

import numpy as np

NATIVE_REWARD_SHA256 = 'edd15fad08241ce23f9800a326fda345960a66281eacdd89b9a5b47cf31a3ffd'
COMPONENTS = ('wipe', 'reach', 'contact', 'press', 'complete', 'excess_force', 'acceleration', 'collision_limit')
STATIC_COMPONENTS = ('reach', 'contact', 'press')


def native_components(raw, before, force, collision, limit, ncon, gripper_contact, acceleration):
    """Pure reads after the original call; branch ordering matches robosuite 1.5.2."""
    parts = dict.fromkeys(COMPONENTS, 0.)
    if collision or limit:
        if raw.reward_shaping:
            parts['collision_limit'] = float(raw.arm_limit_collision_penalty)
    else:
        if raw.reward_shaping:
            parts['wipe'] = (len(raw.wiped_markers)-before)*raw.unit_wiped_reward
            if len(raw.wiped_markers) < raw.num_markers:
                distance = float(np.linalg.norm(raw._get_wipe_information()[2]))
                parts['reach'] = raw.distance_multiplier*(1-np.tanh(raw.distance_th_multiplier*distance))
            if ncon and gripper_contact:
                parts['contact'] = raw.wipe_contact_reward
            if force > raw.pressure_threshold_max:
                parts['excess_force'] = -raw.excess_force_penalty_mul*force
            elif force > raw.pressure_threshold and ncon > 1:
                parts['press'] = raw.wipe_contact_reward + .01*force
                if ncon > 50:
                    parts['press'] += 10*raw.wipe_contact_reward
            parts['acceleration'] = -raw.ee_accel_penalty*acceleration
        if len(raw.wiped_markers) == raw.num_markers:
            parts['complete'] = raw.task_complete_reward
    scale = raw.reward_scale*raw.reward_normalization_factor if raw.reward_scale else 1.
    return {key: float(value*scale) for key, value in parts.items()}


class NativeRewardObserver:
    """Instance-local observer installed after preparation; no second reward call."""
    def __init__(self, raw, config):
        actual_hash = hashlib.sha256(inspect.getsource(type(raw).reward).encode()).hexdigest()
        if actual_hash != config['native_reward_source_sha256']:
            raise ValueError('Native Wipe.reward source differs from the checked reward contract')
        self.raw, self.config = raw, config
        self.had_instance_reward = 'reward' in raw.__dict__
        self.instance_reward = raw.__dict__.get('reward')
        self.original = raw.reward
        self.last = None
        self.calls = 0
        self.callback = self.call
        raw.reward = self.callback

    def call(self, action=None):
        raw = self.raw
        before = len(raw.wiped_markers)
        force = max(np.linalg.norm(np.asarray(raw.robots[0].recent_ee_forcetorques[a].current[:3])) for a in raw.robots[0].arms)
        collision = bool(raw.check_contact(raw.robots[0].robot_model))
        limit = bool(raw.robots[0].check_q_limits())
        ncon, gripper_contact = int(raw.sim.data.ncon), bool(raw._has_gripper_contact)
        acceleration = max(np.mean(abs(raw.robots[0].recent_ee_acc[a].current)) for a in raw.robots[0].arms)
        actual = float(self.original(action))  # The only call that updates erased markers.
        parts = native_components(raw, before, force, collision, limit, ncon, gripper_contact, acceleration)
        error = math.fsum(parts.values())-actual
        if (not math.isfinite(actual) or not all(math.isfinite(value) for value in parts.values())
                or abs(error) > self.config['sum_atol']+self.config['sum_rtol']*abs(actual)):
            raise RuntimeError(f'Native reward component conservation failed: {error}')
        self.calls += 1
        self.last = {'parts': parts, 'native_reward': actual, 'sum_error': error,
                     'new_markers': len(raw.wiped_markers)-before,
                     'complete': len(raw.wiped_markers) == raw.num_markers,
                     'unsafe': collision or limit}
        return actual

    def close(self):
        if self.raw.__dict__.get('reward') is self.callback:
            if self.had_instance_reward:
                self.raw.reward = self.instance_reward
            else:
                del self.raw.reward
