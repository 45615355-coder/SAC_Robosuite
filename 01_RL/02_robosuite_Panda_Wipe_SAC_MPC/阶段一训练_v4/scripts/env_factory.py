"""Explicit revision routing; missing revision preserves the legacy v2 chain."""
import copy
import json
from pathlib import Path

from legacy_env_factory import DEFAULT_CONFIG, PROJECT_ROOT
from legacy_env_factory import make_env as make_legacy_env
from legacy_env_factory import validate_config as validate_legacy_config

LEGACY_REVISION = 'wipe_rgb_force_state_v2'
VISUAL_REVISION = 'wipe_stage1_v3_visprio_r1'
REWARD_REVISION = 'wipe_stage1_v3_stallreward_r1'
PBRS_REVISION = 'wipe_stage1_v3_visprio_pbrs_r1'
NO_CONTACT_REVISION = 'wipe_stage1_v4_visprio_pbrs_nocontact_r1'
SCHEMAS = {
    LEGACY_REVISION: 'wipe_rgb_force_state_v2',
    VISUAL_REVISION: 'wipe_rgb_force_state_v3_visprio',
    REWARD_REVISION: 'wipe_rgb_force_state_v2',
    PBRS_REVISION: 'wipe_rgb_force_state_v3_visprio',
    NO_CONTACT_REVISION: 'wipe_rgb_force_state_v3_visprio',
}


def environment_revision(config):
    revision = config.get('environment_revision', LEGACY_REVISION)
    if revision not in SCHEMAS:
        raise ValueError(f'Unknown environment_revision: {revision!r}')
    return revision


def read_config(path=None):
    path = Path(path or DEFAULT_CONFIG).resolve()
    config = json.loads(path.read_text())
    config['_camera'] = config.get('_camera') or json.loads((path.parent/config['camera_config']).read_text())
    config['_observation'] = config.get('_observation') or json.loads((path.parent/config['observation_config']).read_text())
    validate_config(config)
    return config


def validate_config(config):
    if 'environment_revision' in config['env']:
        raise ValueError('environment_revision belongs to the project environment, not robosuite.make kwargs')
    revision = environment_revision(config)
    if revision == NO_CONTACT_REVISION:
        from nocontact_pbrs_reward import NO_CONTACT_SETTINGS
        if config.get('contact_reward_removal') != NO_CONTACT_SETTINGS:
            raise ValueError('No-contact revision requires the complete frozen contact_reward_removal settings')
    elif 'contact_reward_removal' in config:
        raise ValueError('contact_reward_removal requires the explicit no-contact environment_revision')
    schema = config['_observation']['schema']
    if schema != SCHEMAS[revision]:
        raise ValueError(f'environment_revision/schema mismatch: {revision} requires {SCHEMAS[revision]}, got {schema}')
    compatible = copy.deepcopy(config)
    compatible['_observation']['schema'] = SCHEMAS[LEGACY_REVISION]
    validate_legacy_config(compatible)
    if revision in [VISUAL_REVISION, PBRS_REVISION, NO_CONTACT_REVISION]:
        if 'stall_reward' in config:
            raise ValueError('Visual-only revision must not enable reward correction')
        expected = {'mode': 'visible_first_memory_fallback', 'visible_min_pixels': 1, 'tie_break': 'row_major'}
        if config.get('visual_target_selection') != expected:
            raise ValueError('visprio_r1 requires visible_min_pixels=1, row-major ties and no extra noise filtering')
        if revision in [PBRS_REVISION, NO_CONTACT_REVISION]:
            from pbrs_reward import validate_pbrs_config
            validate_pbrs_config(config)
        elif 'pbrs_reward' in config:
            raise ValueError('PBRS settings require the explicit PBRS environment_revision')
    elif revision == REWARD_REVISION:
        if 'pbrs_reward' in config:
            raise ValueError('R1 must not enable PBRS')
        if 'visual_target_selection' in config:
            raise ValueError('Reward-only revision must retain the legacy RGB target selection')
        from reward_components import NATIVE_REWARD_SHA256
        reward = config.get('stall_reward', {})
        if set(reward) != {'no_progress_steps', 'static_retention', 'native_reward_source_sha256', 'sum_atol', 'sum_rtol'}:
            raise ValueError('Incomplete or unknown stall_reward settings')
        if type(reward['no_progress_steps']) is not int or reward['no_progress_steps'] < 1:
            raise ValueError('no_progress_steps must be a positive integer')
        if reward['static_retention'] != 0.0:
            raise ValueError('stallreward_r1 requires static_retention=0')
        if reward['native_reward_source_sha256'] != NATIVE_REWARD_SHA256:
            raise ValueError('Unsupported native reward contract')
        if reward['sum_atol'] != 1e-6 or reward['sum_rtol'] != 1e-5:
            raise ValueError('Native reward conservation tolerances must remain 1e-6 / 1e-5')
        if not config['env']['reward_shaping'] or config['env']['reward_scale'] != 1.0:
            raise ValueError('R1 requires the archived dense reward / reward_scale=1.0')
    elif 'visual_target_selection' in config or 'stall_reward' in config or 'pbrs_reward' in config:
        raise ValueError('Branch parameters require an explicit environment_revision')


def make_env(config=None):
    config = read_config() if config is None else config
    validate_config(config)
    revision = environment_revision(config)
    if revision == LEGACY_REVISION:
        return make_legacy_env(config)
    if revision == REWARD_REVISION:
        from reward_wrappers import StallRewardWrapper
        return StallRewardWrapper(make_legacy_env(config), config['stall_reward'])
    from native_adapter import NativeWipeWrapper
    from wrappers import OSCActionWrapper
    from visual_priority import VisiblePriorityObservationWrapper
    adapter = NativeWipeWrapper(config, config['_camera'])
    osc = OSCActionWrapper(adapter, config)
    env = VisiblePriorityObservationWrapper(osc, config['_observation'], config['_camera'], config['visual_target_selection'])
    if revision == NO_CONTACT_REVISION:
        from nocontact_pbrs_reward import NoContactPBRSRewardWrapper
        return NoContactPBRSRewardWrapper(env, config['pbrs_reward'])
    if revision == PBRS_REVISION:
        from pbrs_reward import PBRSRewardWrapper
        return PBRSRewardWrapper(env, config['pbrs_reward'])
    return env
