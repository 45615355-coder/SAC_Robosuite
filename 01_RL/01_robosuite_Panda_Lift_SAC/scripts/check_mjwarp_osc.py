"""Compare native Panda OSC against batched Torch OSC with Warp physics."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from common import configure_console
from lift_env import LiftEnv


VELOCITY_LIMIT = 2e-2


def model_data(env):
    return env.raw.sim.model._model, env.raw.sim.data._data


def mv(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def rotation_vector_matrix(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(-1, 3, 3)
    angle = torch.linalg.vector_norm(vector, dim=-1)[:, None, None]
    identity = torch.eye(3, dtype=vector.dtype, device=vector.device)
    return identity + torch.sinc(angle / torch.pi) * skew + 0.5 * torch.sinc(angle / (2 * torch.pi)).square() * (skew @ skew)


class PandaOSC:
    """Batched fixed-impedance, base-frame, achieved-delta OSC for Panda Lift."""

    def __init__(self, env, device, dtype):
        model, _ = model_data(env)
        robot = env.raw.robots[0]
        controller = robot.part_controllers["right"]
        gripper = robot.part_controllers["right_gripper"]
        expected = (controller.name == "OSC_POSE" and controller.impedance_mode == "fixed"
                    and controller.input_ref_frame == "base" and controller.input_type == "delta"
                    and controller._goal_update_mode == "achieved" and controller.uncoupling
                    and controller.interpolator_pos is None and controller.interpolator_ori is None
                    and controller.position_limits is None and controller.orientation_limits is None
                    and gripper.interpolator is None and env.raw.lite_physics
                    and model.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER)
        if not expected:
            raise ValueError("This check requires the stock Panda Lift OSC configuration")
        self.dtype = dtype
        self.site = model.site(controller.ref_name).id
        self.base_site = model.site(f"{controller.naming_prefix}{controller.part_name}_center").id
        if model.site_bodyid[self.base_site] != 0:
            base = int(model.site_bodyid[self.base_site])
            while base and model.body_dofnum[base] == 0:
                base = int(model.body_parentid[base])
            if base:
                raise ValueError("The controller base must be fixed for this check")
        self.qpos_index = torch.tensor(controller.qpos_index, device=device)
        self.qvel_index = torch.tensor(controller.qvel_index, device=device)
        self.arm_actuators = robot._ref_actuators_indexes_dict["right"]
        self.grip_actuators = robot._ref_actuators_indexes_dict["right_gripper"]
        self.kp, self.kd = self.tensor(controller.kp), self.tensor(controller.kd)
        self.ctrl_min, self.ctrl_max = self.tensor(model.actuator_ctrlrange.T)
        self.action_min, self.action_max = self.tensor(np.stack((controller.input_min, controller.input_max)))
        self.output_min = self.tensor(controller.output_min)
        self.action_scale = self.tensor(controller.output_max - controller.output_min) / (self.action_max - self.action_min)
        self.grip_speed = self.tensor([-robot.gripper["right"].speed, robot.gripper["right"].speed])
        self.grip_scale = gripper.use_action_scaling

    def tensor(self, value):
        return torch.as_tensor(np.asarray(value), dtype=self.dtype, device=self.qpos_index.device)

    def goals(self, actions, site_pos, site_mat, grip_state):
        clipped = actions[:, :6].clamp(self.action_min, self.action_max)
        delta = (clipped - self.action_min) * self.action_scale + self.output_min
        base = site_mat[:, self.base_site]
        goal_pos = site_pos[:, self.site] + mv(base, delta[:, :3])
        goal_mat = base @ rotation_vector_matrix(delta[:, 3:]) @ base.mT @ site_mat[:, self.site]
        grip = (grip_state + self.grip_speed * actions[:, 6:].sign()).clamp(-1, 1)
        return goal_pos, goal_mat, grip

    def control(self, qpos, qvel, site_pos, site_mat, mass, jac, bias, initial_joints, goals):
        goal_pos, goal_mat, grip = goals
        mass = mass[:, self.qvel_index][:, :, self.qvel_index]
        jac = jac[:, :, self.qvel_index]
        velocity = qvel[:, self.qvel_index]
        position_error = goal_pos - site_pos[:, self.site]
        orientation_error = 0.5 * torch.linalg.cross(site_mat[:, self.site].mT, goal_mat.mT, dim=-1).sum(dim=1)
        desired = torch.cat((position_error, orientation_error), dim=1) * self.kp - mv(jac, velocity) * self.kd

        # The native controller uses separate task-space inertias for translation and rotation.
        inv_mass_jac_t = torch.linalg.solve_ex(mass, jac.mT)[0]
        inverse_inertia = jac @ inv_mass_jac_t
        full = torch.linalg.pinv(inverse_inertia, hermitian=True, rtol=1e-6)
        position = torch.linalg.pinv(inverse_inertia[:, :3, :3], hermitian=True, rtol=1e-6)
        orientation = torch.linalg.pinv(inverse_inertia[:, 3:, 3:], hermitian=True, rtol=1e-6)
        wrench = torch.cat((mv(position, desired[:, :3]), mv(orientation, desired[:, 3:])), dim=1)
        nullspace = torch.eye(mass.shape[-1], dtype=mass.dtype, device=mass.device) - inv_mass_jac_t @ full @ jac
        posture = 10 * (initial_joints - qpos[:, self.qpos_index]) - (2 * np.sqrt(10)) * velocity
        arm = mv(jac.mT, wrench) + bias[:, self.qvel_index] + mv(nullspace.mT, mv(mass, posture))

        controls = torch.empty((qpos.shape[0], self.ctrl_min.numel()), dtype=qpos.dtype, device=qpos.device)
        controls[:, self.arm_actuators] = arm
        grip_low, grip_high = self.ctrl_min[self.grip_actuators], self.ctrl_max[self.grip_actuators]
        if self.grip_scale:
            grip = grip_low + (grip + 1) * 0.5 * (grip_high - grip_low)
        controls[:, self.grip_actuators] = grip
        return controls.clamp(self.ctrl_min, self.ctrl_max)


def run_native(env, action, substeps):
    raw = env.raw
    model, data = model_data(env)
    controller = raw.robots[0].part_controllers["right"]
    raw.sim.step1()
    initial = mujoco.MjData(model)
    mujoco.mj_copyData(initial, model, data)
    posture = controller.initial_joint.copy()
    grip = raw.robots[0].gripper["right"].current_action.copy()
    controls, velocities, contact_counts = [], [], []
    for step in range(substeps):
        if step:
            raw.sim.step1()
        raw._pre_action(action, policy_step=(step == 0))
        controls.append(data.ctrl.copy())
        raw.sim.step2()
        velocities.append(data.qvel.copy())
        contact_counts.append(data.ncon)
    return initial, posture, grip, np.stack(controls), data.qpos.copy(), np.stack(velocities), contact_counts


def state_batch(controller, models, initial):
    masses, jacobians = [], []
    for model, data in zip(models, initial):
        mass = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, mass, data.qM)
        jac = np.empty((6, model.nv))
        mujoco.mj_jacSite(model, data, jac[:3], jac[3:], controller.site)
        masses.append(mass)
        jacobians.append(jac)
    arrays = [np.stack([getattr(data, key) for data in initial]) for key in ("qpos", "qvel", "site_xpos", "site_xmat")]
    arrays[3] = arrays[3].reshape(len(initial), -1, 3, 3)
    return [controller.tensor(value) for value in (*arrays, masses, jacobians, [data.qfrc_bias for data in initial])]


def checked_error(label, actual, expected, limit):
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    print(f"{label} | 最大绝对差 {error:.6g} | 检查阈值 {limit:g}", flush=True)
    if not np.isfinite(error) or error > limit:
        raise RuntimeError(f"{label} 超出检查阈值")


def report_velocity(model, observed, expected, contacts, native_contacts, first_seed, label):
    error = np.abs(observed - expected)
    if not np.isfinite(error).all():
        print(f"{label} | 速度出现非有限值", flush=True)
        return
    first_crossing = np.flatnonzero((error > VELOCITY_LIMIT).any(axis=(0, 2)))
    worst = np.unravel_index(error.argmax(), error.shape)
    world, step, dof = worst
    joint = int(model.dof_jntid[dof])
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    offset = int(dof - model.jnt_dofadr[joint])
    unit = "rad/s"
    component = "旋转"
    if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
        component = ("平移X", "平移Y", "平移Z", "旋转X", "旋转Y", "旋转Z")[offset]
        unit = "m/s" if offset < 3 else "rad/s"
    elif model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE:
        component, unit = "平移", "m/s"
    print(f"{label} | 全程最大速度差 {error[worst]:.6g} {unit} | "
          f"seed={first_seed + world} | 子步 {step + 1} | qvel[{dof}] {name} {component} | "
          f"CPU {expected[worst]:.6g} | GPU {observed[worst]:.6g} | "
          f"接触 CPU {native_contacts[world, step]} / GPU {contacts[world, step]}", flush=True)
    if first_crossing.size:
        print(f"{label} | 首次超阈值子步 {first_crossing[0] + 1}", flush=True)


def put_lift_batch_model(models, mjw, wp):
    """Keep each robosuite world's sampled box geometry and compiled dynamics."""
    gpu_model = mjw.put_model(models[0])
    for name in ("geom_size", "geom_aabb", "geom_rbound", "body_mass", "body_inertia",
                 "body_subtreemass", "body_invweight0", "dof_invweight0"):
        shared = getattr(gpu_model, name)
        if shared.shape[0] != 1:
            raise ValueError(f"Unexpected shared model shape for {name}: {shared.shape}")
        shape = (len(models), *shared.shape[1:])
        values = np.stack([getattr(model, name) for model in models])
        setattr(gpu_model, name, wp.array(values, shape=shape, dtype=shared.dtype, device=shared.device))
    return gpu_model


def check_warp(env, models, initial, actions, posture, grip, reference, qpos, qvel, native_contacts, first_seed):
    import mujoco_warp as mjw
    import warp as wp

    wp.init()
    print(f"检查 GPU 闭环 | {torch.cuda.get_device_name(0)} | {len(initial)} 环境 | {reference.shape[1]} 子步", flush=True)
    control = PandaOSC(env, "cuda:0", torch.float32)
    worlds = len(initial)
    model = models[0]
    j_shape = (worlds, 3, model.nv)
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        gpu_model = put_lift_batch_model(models, mjw, wp)
        cube = model.geom("cube_g0").id
        print(f"GPU 方块半高按环境设置 | 首个 {models[0].geom_size[cube, 2]:.8f} m | "
              f"末个 {models[-1].geom_size[cube, 2]:.8f} m", flush=True)

        def initial_data():
            data = mjw.put_data(model, initial[0], nworld=worlds, nconmax=64, njmax=256)
            for key in ("qpos", "qvel", "qacc_warmstart", "ctrl"):
                wp.to_torch(getattr(data, key)).copy_(control.tensor(np.stack([getattr(d, key) for d in initial])))
            return data

        def snapshot(data):
            world_ids = wp.to_torch(data.contact.worldid)
            valid = torch.arange(data.naconmax, device=world_ids.device) < wp.to_torch(data.nacon)[0]
            counts = ((world_ids == world_range) & valid).sum(dim=1)
            return wp.to_torch(data.qvel).clone(), counts

        data = initial_data()
        jacp, jacr = wp.empty(j_shape, dtype=float), wp.empty(j_shape, dtype=float)
        body_ids = wp.full(worlds, int(model.site_bodyid[control.site]), dtype=int)
        actions, posture, grip = (control.tensor(value) for value in (actions, posture, grip))
        world_range = torch.arange(worlds, device="cuda:0")[:, None]
        trace, velocities, contacts = [], [], []
        for step in range(reference.shape[1]):
            mjw.step1(gpu_model, data)
            site_pos = wp.to_torch(data.site_xpos)
            site_mat = wp.to_torch(data.site_xmat).reshape(worlds, model.nsite, 3, 3)
            point = site_pos[:, control.site].contiguous()
            mjw.jac(gpu_model, data, jacp, jacr, wp.from_torch(point, dtype=wp.vec3), body_ids)
            jac = torch.cat((wp.to_torch(jacp), wp.to_torch(jacr)), dim=1)
            if step == 0:
                goals = control.goals(actions, site_pos, site_mat, grip)
            motor = control.control(wp.to_torch(data.qpos), wp.to_torch(data.qvel), site_pos, site_mat,
                                    wp.to_torch(data.M), jac, wp.to_torch(data.qfrc_bias), posture, goals)
            trace.append(motor)
            wp.to_torch(data.ctrl).copy_(motor)
            mjw.step2(gpu_model, data)
            velocity, counts = snapshot(data)
            velocities.append(velocity)
            contacts.append(counts)

        velocities = torch.stack(velocities, dim=1).cpu().numpy()
        contacts = torch.stack(contacts, dim=1).cpu().numpy()
        report_velocity(model, velocities, qvel, contacts, native_contacts, first_seed, "GPU 闭环")
        if np.max(np.abs(velocities[:, -1] - qvel[:, -1])) > VELOCITY_LIMIT:
            # Drive Warp with exactly the CPU actuator controls to isolate the simulator.
            replay = initial_data()
            controls = control.tensor(reference)
            replay_velocities, replay_contacts = [], []
            for motor in controls.unbind(dim=1):
                mjw.step1(gpu_model, replay)
                wp.to_torch(replay.ctrl).copy_(motor)
                mjw.step2(gpu_model, replay)
                velocity, counts = snapshot(replay)
                replay_velocities.append(velocity)
                replay_contacts.append(counts)
            replay_velocities = torch.stack(replay_velocities, dim=1).cpu().numpy()
            replay_contacts = torch.stack(replay_contacts, dim=1).cpu().numpy()
            report_velocity(model, replay_velocities, qvel, replay_contacts, native_contacts, first_seed, "GPU 重放 CPU 控制量")
            print(f"GPU 重放 CPU 控制量 | 末态最大速度分量差 {np.max(np.abs(replay_velocities[:, -1] - qvel[:, -1])):.6g}", flush=True)

        checked_error("Warp 首子步执行器控制量", trace[0].cpu(), reference[:, 0], 5e-3)
        checked_error("Warp 全控制周期执行器控制量", torch.stack(trace, dim=1).cpu(), reference, 0.1)
        checked_error("Warp 末态 qpos", wp.to_torch(data.qpos).cpu(), qpos, 2e-3)
        checked_error("Warp 末态 qvel", velocities[:, -1], qvel[:, -1], VELOCITY_LIMIT)
    print(f"{worlds} 环境 GPU 闭环检查通过", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "sac_baseline.json")
    parser.add_argument("--worlds", type=int, default=16, help="Number of parallel Panda worlds")
    parser.add_argument("--cpu-only", action="store_true", help="Only verify the batched Torch controller on CPU")
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("--worlds must be positive")
    configure_console()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    with ExitStack() as stack:
        envs = []
        for index in range(args.worlds):
            env = LiftEnv(config["env"], seed=config["seed"] + index)
            stack.callback(env.close)
            envs.append(env)
        models = [model_data(env)[0] for env in envs]
        model = models[0]
        if mujoco.mj_isSparse(model):
            raise ValueError("This check requires the Panda dense inertia layout")
        substeps = int(envs[0].raw.control_timestep / envs[0].raw.model_timestep)
        actions = np.random.default_rng(config["seed"]).uniform(-0.2, 0.2, (args.worlds, 7))
        initial, posture, grip, references, qpos, qvel, native_contacts = zip(
            *(run_native(env, action, substeps) for env, action in zip(envs, actions))
        )
        cpu = PandaOSC(envs[0], "cpu", torch.float64)
        states = state_batch(cpu, models, initial)
        goals = cpu.goals(cpu.tensor(actions), states[2], states[3], cpu.tensor(grip))
        motor = cpu.control(*states, cpu.tensor(posture), goals)
        reference = np.stack(references)
        # On the first action robosuite can reuse the inertia cached during reset.
        checked_error("CPU 批量 Torch OSC 与原生 robosuite 首子步", motor.numpy(), reference[:, 0], 2e-3)
        if not args.cpu_only:
            check_warp(envs[0], models, initial, actions, posture, grip, reference,
                       np.stack(qpos), np.stack(qvel), np.stack(native_contacts), config["seed"])


if __name__ == "__main__":
    main()
