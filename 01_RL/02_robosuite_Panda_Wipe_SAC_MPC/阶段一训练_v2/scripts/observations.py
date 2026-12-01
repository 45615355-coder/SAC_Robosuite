"""Explicit, audited 23-channel policy assembly. Never reads task truth."""
import numpy as np


def assemble_observation(proprio, velocity, force_debiased, joint_limits, vision, config):
    position = (np.asarray(proprio['robot0_eef_pos']) - config['table_origin_world_m']) / config['position_scale_m']
    velocity = np.asarray(velocity) / config['velocity_scale_m_per_s']
    q = np.asarray(proprio['robot0_joint_pos'])
    joint = 2 * (q - joint_limits[:, 0]) / (joint_limits[:, 1] - joint_limits[:, 0]) - 1
    force = np.asarray(force_debiased)
    low, high = config['force_clip']
    force_features = np.r_[np.clip(force / config['force_scale_N'], low, high),
                           np.clip(np.linalg.norm(force) / config['force_scale_N'], 0, high)]
    visual = vision.features.copy()
    visual[3] = np.tanh(max(float(visual[3]), 0.) / config['distance_transform']['scale'])
    obs = np.r_[position, velocity, joint, force_features, visual, vision.tool_valid, vision.target_valid].astype(np.float32)
    if obs.shape != (23,) or not np.isfinite(obs).all():
        raise ValueError('Policy observation must be a finite float32 vector of length 23')
    return obs
