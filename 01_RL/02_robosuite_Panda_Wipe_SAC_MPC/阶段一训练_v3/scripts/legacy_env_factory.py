"""Build the two-stage project's implemented stage-one environment. No training."""
import json
from pathlib import Path

from native_adapter import NativeWipeWrapper
from wrappers import OSCActionWrapper, WipeObservationWrapper

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT/'configs/stage1_osc.json'


def read_config(path=None):
    path = Path(path or DEFAULT_CONFIG).resolve()
    config = json.loads(path.read_text())
    camera = config.get('_camera') or json.loads((path.parent/config['camera_config']).read_text())
    observation = config.get('_observation') or json.loads((path.parent/config['observation_config']).read_text())
    config['_camera'], config['_observation'] = camera, observation
    validate_config(config)
    return config


def validate_config(config):
    observation=config['_observation']
    if observation['dimension'] != 23 or observation['schema']!='wipe_rgb_force_state_v2':
        raise ValueError('This environment requires the v2 23D observation schema')
    if config['env']['control_freq'] != 20: raise ValueError('Current checked control rate is 20 Hz')
    if not config['env']['lite_physics']: raise ValueError('Physics force observer currently requires lite_physics=True')
    init=config['initialization']
    maximum_init=2*init['move_max_steps']+2*init['settle_steps']+init['force_calibration_steps']
    if config['task_horizon']<1 or config['env']['horizon']<=config['task_horizon']+maximum_init:
        raise ValueError('Native horizon must exceed pure task horizon plus the full initialization upper bound')
    if observation['distance_transform']!={'type':'tanh','scale':3.0}:
        raise ValueError('v2 distance convention is tanh(d_norm / 3.0)')


def make_env(config=None):
    config = read_config() if config is None else config
    validate_config(config)
    adapter = NativeWipeWrapper(config, config['_camera'])
    osc = OSCActionWrapper(adapter, config)
    return WipeObservationWrapper(osc, config['_observation'], config['_camera'])
