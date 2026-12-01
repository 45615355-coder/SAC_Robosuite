"""OSC preparation and action Wrapper; RGB/force/proprioception observation Wrapper."""
import time

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from observations import assemble_observation
from perception import RGBPerception


class OSCActionWrapper(gym.Wrapper):
    def __init__(self, adapter, config):
        super().__init__(adapter)
        self.adapter, self.config = adapter, config
        self.action_space = gym.spaces.Box(-1., 1., (3,), np.float32)
        self.reference_rotation = np.asarray(config['action']['orientation_matrix_world'], float)
        self.translation_scale = np.asarray(config['action']['translation_scale_m'], float)
        self.initial_rgb = None

    def pose(self):
        raw = self.adapter.raw
        sid = raw.robots[0].eef_site_id['right']
        return raw.sim.data.site_xpos[sid].copy(), raw.sim.data.site_xmat[sid].reshape(3, 3).copy()

    def pose_error(self):
        return Rotation.from_matrix(self.reference_rotation @ self.pose()[1].T).as_rotvec()

    def native_action(self, delta_world):
        controller = self.adapter.raw.robots[0].part_controllers['right']
        delta_base = controller.origin_ori.T @ delta_world
        error_base = controller.origin_ori.T @ self.pose_error()
        return np.clip(np.r_[delta_base / .05,
            self.config['action']['orientation_gain'] * error_base / .5], -1, 1)

    def _move_to(self, target, stage, counts):
        cfg = self.config['initialization']
        for _ in range(cfg['move_max_steps']):
            position, _ = self.pose()
            error = np.asarray(target) - position
            if np.linalg.norm(error) < cfg['position_tolerance_m'] and np.linalg.norm(self.pose_error()) < cfg['orientation_tolerance_rad']:
                return
            delta = np.clip(error, -cfg['move_step_m'], cfg['move_step_m'])
            _, _, terminal, _, info = self.adapter.step(self.native_action(delta))
            counts[stage] += 1
            if terminal:
                raise RuntimeError(f'Initialization failed during {stage}: {info["termination_reason"]}')
        raise RuntimeError(f'Preparation did not converge during {stage}: position={self.pose()[0]} target={target}')

    def reset(self, *, seed=None, options=None):
        start = time.perf_counter()
        obs, info = self.adapter.reset(seed=seed, options=options)
        if seed is not None:self.action_space.seed(seed)
        raw = self.adapter.raw
        cfg = self.config['initialization']
        counts = {'hover':0, 'settle':0, 'calibration':0, 'predescent':0, 'ready_settle':0}
        old_ignore = raw.ignore_done
        raw.ignore_done = True  # Initialization has its own bounded step budget.
        hover = np.asarray(cfg['hover_position_world_m'], float)
        try:
            self._move_to(hover, 'hover', counts)
            for _ in range(cfg['settle_steps']):
                _, _, terminal, _, _ = self.adapter.step(self.native_action(hover - self.pose()[0])); counts['settle'] += 1
                if terminal: raise RuntimeError('Natural terminal during suspended settling')
            self.initial_rgb = self.adapter.capture_rgb()
            forces = []
            for _ in range(cfg['force_calibration_steps']):
                _, _, terminal, _, details = self.adapter.step(self.native_action(hover - self.pose()[0]))
                counts['calibration'] += 1
                if terminal: raise RuntimeError('Natural terminal during force calibration')
                if raw.sim.data.ncon: raise RuntimeError('Force calibration must be contact-free')
                forces.append(details['force_raw_N'])
            self.adapter.force_bias = np.asarray(forces).mean(axis=0)
            ready = np.asarray(self.config['_observation']['table_origin_world_m']) + cfg['ready_position_table_m']
            self._move_to(ready, 'predescent', counts)
            for _ in range(cfg['settle_steps']):
                obs, _, terminal, _, _ = self.adapter.step(self.native_action(ready - self.pose()[0])); counts['ready_settle'] += 1
                if terminal: raise RuntimeError('Natural terminal during ready settling')
            # Task truth here is an initialization diagnostic, never a policy input or a motion target.
            if raw.wiped_markers: raise RuntimeError('Initialization unexpectedly erased dirt')
        finally:
            raw.ignore_done = old_ignore
        # Preserve native initialization steps; only the outer pure-task clock starts at zero.
        raw.done = False
        self.adapter.physics_samples = []
        limits = raw.sim.model.jnt_range[raw.robots[0]._ref_joint_indexes].copy()
        self.joint_limits = limits
        self.previous_action = np.zeros(3)
        self.previous_position = self.pose()[0]
        info['initialization'] = {'seed':self.adapter.current_seed, 'steps_by_stage':counts,
            'steps_total':sum(counts.values()), 'seconds_wall':time.perf_counter()-start,
            'seconds_simulation':sum(counts.values())/raw.control_freq,
            'force_bias_N':self.adapter.force_bias.tolist(), 'force_calibration_std_N':np.std(forces,axis=0).tolist(),
            'ready_position_world_m':self.pose()[0].tolist(),
            'ready_clearance_m':float(self.pose()[0][2]-self.config['_observation']['table_origin_world_m'][2]),
            'ready_orientation_error_rad':float(np.linalg.norm(self.pose_error())),
            'native_steps_at_handoff':raw.timestep, 'task_step_at_handoff':0,
            'maximum_initialization_steps':2*cfg['move_max_steps']+2*cfg['settle_steps']+cfg['force_calibration_steps'],
            'physics_time_s':float(raw.sim.data.time),
            'initial_wiped_markers':len(raw.wiped_markers)}
        return obs, info

    def step(self, action):
        action = np.asarray(action, np.float32)
        if action.shape != (3,) or not np.isfinite(action).all(): raise ValueError('Expected finite 3D translation intent')
        action = np.clip(action, -1, 1)
        position = self.pose()[0]
        delta = self.translation_scale * action
        obs, reward, terminated, truncated, info = self.adapter.step(self.native_action(delta))
        actual = self.pose()[0] - position
        info.update(action_normalized=action.tolist(), commanded_delta_m=delta.tolist(),
            executed_delta_m=actual.tolist(), translation_tracking_error_m=float(np.linalg.norm(actual-delta)),
            orientation_error_rad=float(np.linalg.norm(self.pose_error())),
            action_change_norm=float(np.linalg.norm(action-self.previous_action)))
        self.previous_action = action.copy()
        return obs, reward, terminated, truncated, info


class WipeObservationWrapper(gym.Wrapper):
    def __init__(self, osc, config, camera):
        super().__init__(osc)
        self.adapter, self.osc, self.config = osc.adapter, osc, config
        self.vision = RGBPerception(camera)
        low = np.full(23, -np.inf, np.float32);high = np.full(23,np.inf,np.float32)
        low[13:16],high[13:16] = config['force_clip']
        low[16:23] = [0,0,-1,-1,0,0,0]
        high[16:23] = [config['force_clip'][1],1,1,1,1,1,1]
        self.observation_space = gym.spaces.Box(low,high,dtype=np.float32)
        self.last_vision = None
        self.task_steps = 0

    def _observe(self, proprio, velocity):
        rgb = self.adapter.capture_rgb()
        start = time.perf_counter()
        self.last_vision = self.vision.update(rgb)
        self.perception_seconds = time.perf_counter()-start
        force = self.adapter.raw.robots[0].ee_force['right'] - self.adapter.force_bias
        return assemble_observation(proprio, velocity, force, self.osc.joint_limits, self.last_vision, self.config)

    def reset(self, *, seed=None, options=None):
        started=time.perf_counter()
        proprio, info = self.env.reset(seed=seed, options=options)
        self.vision.reset()
        self.initial_vision = self.vision.update(self.osc.initial_rgb)
        self.last_position = np.asarray(proprio['robot0_eef_pos']).copy()
        obs = self._observe(proprio, np.zeros(3))
        self.task_steps, self.return_sum, self.stagnation = 0, 0., 0
        self.previous_truth_ratio = 0.
        info['initialization'].update(initial_dirt_pixels=self.vision.initial_pixels,
            initial_known_roi_fraction=float(self.initial_vision.known.sum()/max(self.vision._roi(self.osc.initial_rgb.shape[:2]).sum(),1)),
            ready_tool_valid=self.last_vision.tool_valid, render_calls=self.adapter.render_calls,
            render_native_steps=list(self.adapter.render_native_steps), reset_wall_ms=1000*(time.perf_counter()-started))
        return obs, info

    def step(self, action):
        start = time.perf_counter()
        proprio, reward, terminated, truncated, info = self.env.step(action)
        position = np.asarray(proprio['robot0_eef_pos']).copy()
        velocity = (position-self.last_position)*self.adapter.raw.control_freq
        obs = self._observe(proprio, velocity)
        self.last_position = position
        self.task_steps += 1;self.return_sum += reward
        if self.task_steps>=self.osc.config['task_horizon'] and not terminated:
            truncated=True
            info['termination_reason']='horizon'
            self.adapter.raw.done=True
        self.stagnation = self.stagnation+1 if info['truth_wiped_ratio'] <= self.previous_truth_ratio else 0
        self.previous_truth_ratio = info['truth_wiped_ratio']
        # Task truth affects diagnostics only; policy assembly above has already completed.
        info.update(task_steps=self.task_steps, task_time_seconds=self.task_steps/self.adapter.raw.control_freq,
            cumulative_return=self.return_sum, stagnant_steps=self.stagnation,
            stagnation=bool(self.stagnation>=self.osc.config['diagnostics']['stagnation_steps']),
            vision_tool_valid=self.last_vision.tool_valid, vision_target_valid=self.last_vision.target_valid,
            vision_remaining_ratio=float(self.last_vision.features[0]),
            vision_cleared_pixels=self.last_vision.cleared_pixels,
            vision_retained_occluded_pixels=self.last_vision.retained_occluded_pixels,
            vision_memory_pixels=int(self.last_vision.memory.sum()),
            seconds_render=self.adapter.last_render_seconds, seconds_perception=self.perception_seconds,
            seconds_full_step=time.perf_counter()-start)
        return obs, reward, terminated, truncated, info

    def render(self):
        return self.adapter.last_rgb.copy()
