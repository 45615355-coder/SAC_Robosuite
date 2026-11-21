"""Batched Warp physics and Torch task logic behind the SB3 VecEnv API."""

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv

from check_mjwarp_osc import PandaOSC, model_data, put_lift_batch_model
from lift_env import LiftEnv


class LiftTask:
    """The stock Panda Lift state observation and shaped reward."""

    def __init__(self, env, device):
        raw = env.raw
        model, _ = model_data(env)
        robot = raw.robots[0]
        gripper = robot.gripper["right"]
        self.site = robot.eef_site_id["right"]
        self.site_body = int(model.site_bodyid[self.site])
        if not np.array_equal(model.site_quat[self.site], [1, 0, 0, 0]):
            raise ValueError("Warp Lift expects the stock gripper site's local orientation")
        self.eef_body = model.body(robot.robot_model.eef_name["right"]).id
        self.cube = raw.cube_body_id
        self.cube_geom = model.geom(raw.cube.contact_geoms[0]).id
        self.pad_geoms = [model.geom(gripper.important_geoms[f"{side}_fingerpad"][0]).id
                          for side in ("left", "right")]
        self.arm_qpos = torch.tensor(robot._ref_joint_pos_indexes, device=device)
        self.arm_qvel = torch.tensor(robot._ref_joint_vel_indexes, device=device)
        self.grip_qpos = torch.tensor(robot._ref_gripper_joint_pos_indexes["right"], device=device)
        self.grip_qvel = torch.tensor(robot._ref_gripper_joint_vel_indexes["right"], device=device)
        self.success_height = raw.model.mujoco_arena.table_offset[2] + 0.04
        self.reward_shaping = raw.reward_shaping
        self.reward_scale = raw.reward_scale

    def observe(self, qpos, qvel, qacc, xpos, xquat, site_xpos):
        def xyzw(quaternion):
            return quaternion.roll(-1, dims=-1)

        cube_pos = xpos[:, self.cube]
        eef_pos = site_xpos[:, self.site]
        site_quat = xquat[:, self.site_body]
        site_quat = torch.where(site_quat[:, :1] < 0, -site_quat, site_quat)
        arm_pos = qpos[:, self.arm_qpos]
        return torch.cat((cube_pos, xyzw(xquat[:, self.cube]), cube_pos - eef_pos,
                          arm_pos, arm_pos.cos(), arm_pos.sin(), qvel[:, self.arm_qvel], qacc[:, self.arm_qvel],
                          eef_pos, xyzw(xquat[:, self.eef_body]), xyzw(site_quat),
                          qpos[:, self.grip_qpos], qvel[:, self.grip_qvel]), dim=1)

    def reward(self, xpos, site_xpos, grasp):
        cube = xpos[:, self.cube]
        success = cube[:, 2] > self.success_height
        shaped = 0.0
        if self.reward_shaping:
            distance = torch.linalg.vector_norm(cube - site_xpos[:, self.site], dim=1)
            shaped = 1.0 - torch.tanh(10.0 * distance) + 0.25 * grasp
        reward = torch.where(success, 2.25, shaped)
        if self.reward_scale is not None:
            reward = reward * (self.reward_scale / 2.25)
        return reward, success


class WarpLiftVecEnv(VecEnv):
    """GPU physics, OSC, observations and rewards with native reset sampling."""

    def __init__(self, config):
        import mujoco_warp as mjw
        import warp as wp

        self.mjw, self.wp = mjw, wp
        self.device = torch.device("cuda:0")
        use_graph = config.get("warp_cuda_graph", False)
        if type(use_graph) is not bool:
            raise ValueError("warp_cuda_graph must be a boolean")
        self._warp_graphs = {} if use_graph else None
        self.envs = [LiftEnv(config["env"], seed=config["seed"] + i) for i in range(config["n_envs"])]
        example = self.envs[0]
        super().__init__(len(self.envs), example.observation_space, example.action_space)
        model, _ = model_data(example)
        if mujoco.mj_isSparse(model) or model.na or model.neq:
            raise ValueError("Warp Lift expects the stock dense Panda model without actuator state or equalities")
        self.controller = PandaOSC(example, self.device, torch.float32)
        self.task = LiftTask(example, self.device)
        self.horizon = example.raw.horizon
        self.control_freq = example.raw.control_freq
        self.substeps = int(example.raw.control_timestep / example.raw.model_timestep)
        self.model = self.data = None
        wp.init()
        current_stream = torch.cuda.current_stream(self.device)
        self.torch_stream = current_stream
        if use_graph:
            self.torch_stream = torch.cuda.Stream(device=self.device)
            self.torch_stream.wait_stream(current_stream)
        self.stream = wp.stream_from_torch(self.torch_stream)
        with torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.stream):
            jac_shape = (self.num_envs, 3, model.nv)
            self.jacp, self.jacr = wp.empty(jac_shape, dtype=float), wp.empty(jac_shape, dtype=float)
            self.body_ids = wp.full(self.num_envs, int(model.site_bodyid[self.controller.site]), dtype=int)
        self.actions = None

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.envs[i], attr_name) for i in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        for index in self._get_indices(indices):
            setattr(self.envs[index], attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self.envs[i], method_name)(*args, **kwargs) for i in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [isinstance(self.envs[i], wrapper_class) for i in self._get_indices(indices)]

    def close(self):
        if self._warp_graphs is not None:
            self._warp_graphs.clear()
        for env in self.envs:
            env.close()

    @torch.no_grad()
    def reset(self):
        # All batched worlds have the same time limit and no early terminal state.
        observations = []
        for index, (env, seed) in enumerate(zip(self.envs, self._seeds)):
            observation, self.reset_infos[index] = env.reset(seed=seed, options=self._options[index])
            observations.append(observation)
        self._reset_seeds()
        self._reset_options()
        models, initial = zip(*(model_data(env) for env in self.envs))
        robots = [env.raw.robots[0] for env in self.envs]
        with torch.cuda.stream(self.torch_stream), self.wp.ScopedStream(self.stream):
            if self._warp_graphs is not None:
                self._warp_graphs.clear()  # Reset replaces the arrays referenced by captured launches.
            self.posture = self.controller.tensor([robot.part_controllers["right"].initial_joint for robot in robots])
            self.grip = self.controller.tensor([robot.gripper["right"].current_action for robot in robots])
            self.model = put_lift_batch_model(models, self.mjw, self.wp)
            self.data = self.mjw.put_data(models[0], initial[0], nworld=self.num_envs, nconmax=64, njmax=256)
            self.arrays = {name: self.wp.to_torch(getattr(self.data, name)) for name in
                           ("qpos", "qvel", "qacc", "qacc_warmstart", "ctrl", "site_xpos", "site_xmat",
                            "xpos", "xquat", "M", "qfrc_bias", "nacon", "nefc", "mocap_pos", "mocap_quat")}
            for key in ("qpos", "qvel", "qacc_warmstart", "ctrl", "mocap_pos", "mocap_quat"):
                self.arrays[key].copy_(self.controller.tensor([getattr(data, key) for data in initial]))
            self.contact_geoms = self.wp.to_torch(self.data.contact.geom)
            self.contact_worlds = self.wp.to_torch(self.data.contact.worldid)
            self.contact_slots = torch.arange(self.data.naconmax, device=self.device)
            self.world_ids = torch.arange(self.num_envs, device=self.device)[:, None]
        self.elapsed = 0
        self.success_steps = np.zeros(self.num_envs, dtype=np.int32)
        self.streak = self.success_steps.copy()
        self.longest_streak = self.success_steps.copy()
        self.first_success = np.full(self.num_envs, -1, dtype=np.int32)
        self.actions = None
        return np.stack(observations)

    def step_async(self, actions):
        if self.data is None or self.actions is not None:
            raise RuntimeError("Reset Warp Lift and finish any pending step before stepping")
        if actions.shape != (self.num_envs, *self.action_space.shape):
            raise ValueError(f"Unexpected Warp Lift action shape {actions.shape}")
        self.actions = actions

    def _warp_step(self, phase):
        step = getattr(self.mjw, phase)
        graphs = self._warp_graphs
        if graphs is None or self.elapsed == 0:
            # The first action warms the solver kernels before capture.
            step(self.model, self.data)
            return
        if phase not in graphs:
            with self.wp.ScopedCapture(stream=self.stream) as capture:
                step(self.model, self.data)
            graphs[phase] = capture.graph
        self.wp.capture_launch(graphs[phase], stream=self.stream)

    @torch.no_grad()
    def step_wait(self):
        if self.actions is None:
            raise RuntimeError("No Warp Lift step is pending")
        actions, self.actions = self.actions, None
        arrays = self.arrays
        wp, mjw = self.wp, self.mjw
        control, task = self.controller, self.task
        with torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.stream):
            actions = control.tensor(actions)
            for substep in range(self.substeps):
                self._warp_step("step1")
                site_pos = arrays["site_xpos"]
                site_mat = arrays["site_xmat"].reshape(self.num_envs, -1, 3, 3)
                point = site_pos[:, control.site].contiguous()
                mjw.jac(self.model, self.data, self.jacp, self.jacr, wp.from_torch(point, dtype=wp.vec3), self.body_ids)
                jac = torch.cat((wp.to_torch(self.jacp), wp.to_torch(self.jacr)), dim=1)
                if substep == 0:
                    goals = control.goals(actions, site_pos, site_mat, self.grip)
                    self.grip = goals[2]
                motor = control.control(arrays["qpos"], arrays["qvel"], site_pos, site_mat, arrays["M"],
                                        jac, arrays["qfrc_bias"], self.posture, goals)
                arrays["ctrl"].copy_(motor)
                self._warp_step("step2")

            geom_a, geom_b = self.contact_geoms.unbind(dim=1)
            valid_contacts = (self.contact_slots < arrays["nacon"][0]) & (self.contact_worlds == self.world_ids)
            has_pad = []
            for pad in task.pad_geoms:
                is_pair = ((geom_a == pad) & (geom_b == task.cube_geom)) | ((geom_b == pad) & (geom_a == task.cube_geom))
                has_pad.append((valid_contacts & is_pair).any(dim=1))
            grasp = has_pad[0] & has_pad[1]
            rewards, success = task.reward(arrays["xpos"], arrays["site_xpos"], grasp)
            obs = task.observe(*(arrays[key] for key in ("qpos", "qvel", "qacc", "xpos", "xquat", "site_xpos")))
            overflow = (arrays["nacon"][0] >= self.data.naconmax) | (arrays["nefc"] >= self.data.njmax).any()
            overflow = overflow.expand_as(rewards)
            output = torch.cat((obs, rewards[:, None], success[:, None], overflow[:, None]), dim=1).cpu().numpy()
        if not np.isfinite(output).all() or output[:, -1].any():
            raise RuntimeError("Warp Lift produced a non-finite state or reached a contact/constraint capacity")
        obs, rewards, success = output[:, :-3], output[:, -3], output[:, -2].astype(bool)
        self.elapsed += 1
        self.success_steps += success
        self.streak = np.where(success, self.streak + 1, 0)
        self.longest_streak = np.maximum(self.longest_streak, self.streak)
        self.first_success[(self.first_success == -1) & success] = self.elapsed
        done = self.elapsed == self.horizon
        infos = [{"is_success": bool(success[i]), "episode_success": bool(self.success_steps[i]),
                  "final_success": bool(success[i]), "success_fraction": float(self.success_steps[i] / self.elapsed),
                  "first_success_step": int(self.first_success[i]),
                  "max_success_streak_seconds": float(self.longest_streak[i] / self.control_freq),
                  "TimeLimit.truncated": done} for i in range(self.num_envs)]
        if done:
            for info, terminal_observation in zip(infos, obs):
                info["terminal_observation"] = terminal_observation.copy()
            obs = self.reset()
        return obs, rewards, np.full(self.num_envs, done, dtype=bool), infos
