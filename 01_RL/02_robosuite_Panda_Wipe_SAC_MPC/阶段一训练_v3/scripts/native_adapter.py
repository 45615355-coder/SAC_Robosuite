"""Project Wrapper around official GymWrapper: RNG, camera, time semantics, force diagnostics."""
import time

import gymnasium as gym
import numpy as np
import robosuite
from robosuite.wrappers import GymWrapper
from scipy.spatial.transform import Rotation

RAW_KEYS = ('robot0_eef_pos', 'robot0_joint_pos', 'robot0_joint_vel', 'robot0_eef_quat_site')


def classify_end(success, collision, joint_limit, at_horizon):
    terminated = bool(success or collision or joint_limit)
    # A natural terminal on the horizon remains terminal, not a timeout bootstrap.
    truncated = bool(at_horizon and not terminated)
    reason = 'success' if success else 'collision' if collision else 'joint_limit' if joint_limit else 'horizon' if truncated else 'running'
    return terminated, truncated, reason


class NativeWipeWrapper(gym.Wrapper):
    def __init__(self, config, camera):
        self.config, self.camera = config, camera
        self.current_seed = config['seed']
        self.force_bias = np.zeros(3)
        self.physics_samples = []
        self.last_rgb = None
        self.last_render_seconds = 0.
        self._fresh = True
        self._observed_sim = None
        self._original_step2 = None
        super().__init__(self._create(self.current_seed))

    def _create(self, seed):
        raw = robosuite.make('Wipe', robots='Panda', seed=seed, use_object_obs=False,
            use_camera_obs=False, has_renderer=False, has_offscreen_renderer=True,
            renderer='mujoco', **self.config['env'])
        return GymWrapper(raw, keys=list(RAW_KEYS), flatten_obs=False)

    @property
    def raw(self):
        return self.env.env

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            if not self._fresh or seed != self.current_seed:
                self._detach_force_observer()
                self.env.close()
                self.env = self._create(int(seed))
            self.current_seed = int(seed)
        self._fresh = False
        obs, info = self.env.reset()
        self.force_bias = np.zeros(3)
        self._configure_camera()
        self._install_force_observer()
        self.render_calls=0
        self.render_native_steps=[]
        if seed is not None:self.action_space.seed(self.current_seed)
        return obs, info

    def _configure_camera(self):
        raw, cfg = self.raw, self.camera
        cid = raw.sim.model.camera_name2id(cfg['name'])
        pos = np.array(cfg['position_world_m'], dtype=float)
        z = pos - np.array(cfg['look_at_world_m'])
        z /= np.linalg.norm(z)
        up = np.array([0., 0., 1.]) if abs(z[2]) < .99 else np.array([0., 1., 0.])
        x = np.cross(up, z); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        xyzw = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
        raw.sim.model.cam_pos[cid] = pos
        raw.sim.model.cam_quat[cid] = xyzw[[3, 0, 1, 2]]
        raw.sim.model.cam_fovy[cid] = cfg['fovy_degrees']
        raw.sim.forward()

    def _install_force_observer(self):
        """Observe this simulator instance only. Do not change integration or library files."""
        self.physics_samples = []
        self._detach_force_observer()
        if not self.config['diagnostics']['physics_force_samples']:
            return
        sim = self.raw.sim
        previous = sim.step2
        self._observed_sim, self._original_step2 = sim, previous
        sensor = sim.model.sensor_name2id(self.raw.robots[0].gripper['right'].important_sensors['force_ee'])
        adr = int(sim.model.sensor_adr[sensor])

        def observed_step2():
            previous()
            self.physics_samples.append(sim.data.sensordata[adr:adr + 3].copy())

        sim.step2 = observed_step2

    def _detach_force_observer(self):
        if self._observed_sim is not None:
            self._observed_sim.step2 = self._original_step2
        self._observed_sim = self._original_step2 = None

    def capture_rgb(self):
        start = time.perf_counter()
        self.render_calls+=1
        self.render_native_steps.append(self.raw.timestep)
        self.raw.sim._render_context_offscreen.gl_ctx.make_current()
        self.last_rgb = self.raw.sim.render(width=self.camera['width'], height=self.camera['height'],
            camera_name=self.camera['name'])[::-1].copy()
        self.last_render_seconds = time.perf_counter() - start
        return self.last_rgb

    def step(self, action):
        self.physics_samples = []
        start = time.perf_counter()
        obs, reward, _, _, info = self.env.step(action)
        physics_seconds = time.perf_counter() - start
        raw = self.raw
        success = bool(raw._check_success())
        collision = bool(raw.check_contact(raw.robots[0].robot_model))
        joint_limit = bool(raw.robots[0].check_q_limits())
        if raw.timestep>=raw.horizon and not raw.ignore_done:
            raise RuntimeError('Native horizon exhausted before outer task timeout; check initialization reserve')
        terminated, truncated, reason = classify_end(success, collision, joint_limit, False)
        raw.done = bool(terminated or truncated)
        force = raw.robots[0].ee_force['right'].copy()
        debiased = force - self.force_bias
        samples = np.asarray(self.physics_samples).reshape(-1, 3)
        peak_raw = float(np.linalg.norm(samples, axis=1).max()) if len(samples) else None
        peak_debiased = float(np.linalg.norm(samples - self.force_bias, axis=1).max()) if len(samples) else None
        truth_ratio = len(raw.wiped_markers) / raw.num_markers
        info.update(is_success=success, termination_reason=reason, truth_wiped_ratio=truth_ratio,
            force_raw_N=force.tolist(), force_debiased_N=debiased.tolist(),
            force_control_norm_raw_N=float(np.linalg.norm(force)), force_control_norm_debiased_N=float(np.linalg.norm(debiased)),
            force_contact_debiased=bool(np.linalg.norm(debiased)>self.config['diagnostics']['contact_threshold_N']),
            force_physics_peak_raw_N=peak_raw, force_physics_peak_debiased_N=peak_debiased,
            force_physics_sample_count=len(samples), force_control_sample_hz=raw.control_freq,
            force_physics_sample_hz=1 / raw.model_timestep if len(samples) else None,
            native_timestep=raw.timestep, seconds_native_step=physics_seconds)
        return obs, float(reward), terminated, truncated, info

    def render(self):
        return self.capture_rgb()

    def close(self):
        self._detach_force_observer()
        self.env.close()
