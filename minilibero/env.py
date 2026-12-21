import json

import mujoco
import numpy as np

from minilibero.controller import DifferentialIKController, mat_to_quat, mat_to_rotvec
from minilibero.scene import ARM_JOINTS, FINGER_JOINTS, FINGER_OPEN, TABLE_TOP, build_scene_xml
from minilibero.tasks import get_task

DOWN = np.diag([-1.0, 1.0, -1.0])
HOME_EE_POS = np.array([-0.12, 0.0, 0.32])
HOME_SEED = np.array([0.0, 0.338, 0.0, 2.018, 0.0, 0.786, 0.0])
CONTROL_FREQ = 20
CAMERAS = ("agentview", "eye_in_hand")


class MiniLiberoEnv:
    def __init__(self, task, image_size=128, cameras=CAMERAS, control_freq=CONTROL_FREQ, settle_steps=10, render=True):
        self.task = get_task(task) if isinstance(task, str) else task
        self.xml = build_scene_xml(self.task)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.image_size = image_size
        self.cameras = tuple(cameras) if render else ()
        self.control_freq = control_freq
        self.substeps = int(round(1.0 / (control_freq * self.model.opt.timestep)))
        self.settle_steps = settle_steps
        self.controller = DifferentialIKController(self.model)
        self.finger_qpos = np.array([self.model.jnt_qposadr[self._jid(j)] for j in FINGER_JOINTS])
        self.finger_dof = np.array([self.model.jnt_dofadr[self._jid(j)] for j in FINGER_JOINTS])
        self.arm_act = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act{i}") for i in range(1, 8)])
        self.finger_act = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in FINGER_JOINTS])
        self.object_qpos = {o.name: self.model.jnt_qposadr[self._jid(f"{o.name}_joint")] for o in self.task.objects}
        self.object_dof = {o.name: self.model.jnt_dofadr[self._jid(f"{o.name}_joint")] for o in self.task.objects}
        self.home_qpos = self._solve_home()
        self.controller.home_qpos = self.home_qpos
        self.renderer = mujoco.Renderer(self.model, image_size, image_size) if self.cameras else None
        self.rng = np.random.default_rng()
        self.gripper_command = -1.0
        self.steps = 0

    def _jid(self, name):
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

    def _solve_home(self):
        self.controller.iterations = 300
        self.controller.home_qpos = HOME_SEED
        q = self.controller.solve(self.data.qpos, HOME_EE_POS, DOWN, seed=HOME_SEED)
        self.controller.iterations = 8
        return q

    @property
    def language(self):
        return self.task.language

    def sample_object_poses(self):
        placed = []
        poses = {}
        for obj in sorted(self.task.objects, key=lambda o: -o.footprint):
            x0, x1, y0, y1 = obj.region
            for _ in range(1000):
                xy = self.rng.uniform([x0, y0], [x1, y1])
                if all(np.linalg.norm(xy - p) >= max(self.task.min_distance, 1.42 * (obj.footprint + r) + 0.02) for p, r in placed):
                    break
            placed.append((xy, obj.footprint))
            yaw = self.rng.uniform(*obj.yaw_range)
            z = TABLE_TOP + obj.half_height + 0.002
            poses[obj.name] = np.array([xy[0], xy[1], z, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        return poses

    def reset(self, seed=None, state=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.gripper_command = -1.0
        self.steps = 0
        if state is not None:
            self.set_state(state)
            self._apply_ctrl(self.data.qpos[self.controller.qpos_idx], self.gripper_command)
            mujoco.mj_forward(self.model, self.data)
            return self.observe()
        self.data.qpos[self.controller.qpos_idx] = self.home_qpos
        self.data.qpos[self.finger_qpos] = FINGER_OPEN
        for name, pose in self.sample_object_poses().items():
            adr = self.object_qpos[name]
            self.data.qpos[adr:adr + 7] = pose
        self._apply_ctrl(self.home_qpos, -1.0)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self.data.time = 0.0
        return self.observe()

    def _apply_ctrl(self, arm_q, gripper):
        self.data.ctrl[self.arm_act] = arm_q
        self.data.ctrl[self.finger_act] = 0.0 if gripper > 0 else FINGER_OPEN

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.gripper_command = action[6]
        arm_q = self.controller.compute(self.data, action)
        self._apply_ctrl(arm_q, action[6])
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self.steps += 1
        success = self.check_success()
        obs = self.observe()
        done = success or self.steps >= self.task.max_steps
        return obs, float(success), done, {"success": success}

    def get_state(self):
        return np.concatenate([[self.data.time], self.data.qpos, self.data.qvel]).copy()

    def set_state(self, state):
        nq, nv = self.model.nq, self.model.nv
        self.data.time = state[0]
        self.data.qpos[:] = state[1:1 + nq]
        self.data.qvel[:] = state[1 + nq:1 + nq + nv]
        mujoco.mj_forward(self.model, self.data)

    def object_pose(self, name):
        adr = self.object_qpos[name]
        return self.data.qpos[adr:adr + 3].copy(), self.data.qpos[adr + 3:adr + 7].copy()

    def object_velocity(self, name):
        adr = self.object_dof[name]
        return self.data.qvel[adr:adr + 3].copy()

    def ee_pose(self):
        return self.controller.ee_pose(self.data)

    def render(self, camera):
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def observe(self):
        pos, mat = self.ee_pose()
        obs = {
            "joint_states": self.data.qpos[self.controller.qpos_idx].copy(),
            "gripper_states": self.data.qpos[self.finger_qpos].copy(),
            "ee_pos": pos,
            "ee_ori": mat_to_rotvec(mat),
            "ee_quat": mat_to_quat(mat),
        }
        obs["ee_states"] = np.concatenate([obs["ee_pos"], obs["ee_ori"]])
        obs["robot_states"] = np.concatenate([obs["gripper_states"], obs["ee_pos"], obs["ee_quat"]])
        obs["object_states"] = np.concatenate([np.concatenate(self.object_pose(o.name)) for o in self.task.objects])
        for cam in self.cameras:
            obs[f"{cam}_rgb"] = self.render(cam)
        return obs

    def _yaw_frame(self, quat):
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, quat)
        return mat.reshape(3, 3)

    def predicate(self, kind, a, b):
        spec_a = self.task.objects_by_name[a]
        spec_b = self.task.objects_by_name[b]
        pa, _ = self.object_pose(a)
        pb, qb = self.object_pose(b)
        if np.linalg.norm(self.object_velocity(a)) > 0.05:
            return False
        if kind == "on":
            horizontal = np.linalg.norm(pa[:2] - pb[:2]) < spec_b.footprint
            vertical = abs((pa[2] - pb[2]) - (spec_a.half_height + spec_b.half_height)) < 0.015
            return bool(horizontal and vertical)
        if kind == "in":
            local = self._yaw_frame(qb).T @ (pa - pb)
            inner = spec_b.size[0] - spec_b.size[2]
            inside = abs(local[0]) < inner and abs(local[1]) < inner
            below_rim = local[2] < spec_b.size[1]
            return bool(inside and below_rim)
        raise ValueError(f"unknown predicate {kind}")

    def check_success(self):
        return all(self.predicate(*g) for g in self.task.goal)

    def env_args(self):
        return {
            "env_name": "MiniLibero",
            "task": self.task.name,
            "image_size": self.image_size,
            "cameras": list(self.cameras),
            "control_freq": self.control_freq,
            "controller": {"type": "differential_ik", "pos_scale": self.controller.pos_scale, "rot_scale": self.controller.rot_scale},
        }

    def problem_info(self):
        return json.dumps({"problem_name": self.task.name, "language_instruction": self.task.language, "goal": self.task.goal})

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
