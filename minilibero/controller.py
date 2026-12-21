import mujoco
import numpy as np

from minilibero.scene import ARM_JOINTS, EE_SITE


def rotvec_to_mat(rotvec):
    quat = np.zeros(4)
    angle = np.linalg.norm(rotvec)
    if angle < 1e-9:
        return np.eye(3)
    mujoco.mju_axisAngle2Quat(quat, rotvec / angle, angle)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def mat_to_rotvec(mat):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(mat).reshape(9))
    vel = np.zeros(3)
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return vel


def mat_to_quat(mat):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(mat).reshape(9))
    return quat


class DifferentialIKController:
    def __init__(self, model, home_qpos=None, pos_scale=0.05, rot_scale=0.5, damping=0.05, iterations=8, nullspace_gain=0.1):
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE)
        self.qpos_idx = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ARM_JOINTS])
        self.dof_idx = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ARM_JOINTS])
        jnt_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ARM_JOINTS]
        self.lower = model.jnt_range[jnt_ids, 0]
        self.upper = model.jnt_range[jnt_ids, 1]
        self.home_qpos = home_qpos
        self.pos_scale = pos_scale
        self.rot_scale = rot_scale
        self.damping = damping
        self.iterations = iterations
        self.nullspace_gain = nullspace_gain

    def ee_pose(self, data):
        return data.site_xpos[self.site_id].copy(), data.site_xmat[self.site_id].reshape(3, 3).copy()

    def target_from_action(self, data, action):
        pos, mat = self.ee_pose(data)
        target_pos = pos + np.asarray(action[:3]) * self.pos_scale
        target_mat = rotvec_to_mat(np.asarray(action[3:6]) * self.rot_scale) @ mat
        return target_pos, target_mat

    def solve(self, qpos_full, target_pos, target_mat, seed=None):
        scratch = self.scratch
        scratch.qpos[:] = qpos_full
        q = scratch.qpos[self.qpos_idx].copy() if seed is None else np.array(seed, dtype=float)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        eye = np.eye(len(q))
        for _ in range(self.iterations):
            scratch.qpos[self.qpos_idx] = q
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)
            pos = scratch.site_xpos[self.site_id]
            mat = scratch.site_xmat[self.site_id].reshape(3, 3)
            err = np.concatenate([target_pos - pos, mat_to_rotvec(target_mat @ mat.T)])
            mujoco.mj_jacSite(self.model, scratch, jacp, jacr, self.site_id)
            jac = np.vstack([jacp[:, self.dof_idx], jacr[:, self.dof_idx]])
            jjt = jac @ jac.T + (self.damping ** 2) * np.eye(6)
            pinv = jac.T @ np.linalg.inv(jjt)
            dq = pinv @ err
            if self.home_qpos is not None:
                dq += (eye - pinv @ jac) @ (self.nullspace_gain * (self.home_qpos - q))
            q = np.clip(q + dq, self.lower, self.upper)
            if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                break
        return q

    def compute(self, data, action):
        target_pos, target_mat = self.target_from_action(data, action)
        return self.solve(data.qpos, target_pos, target_mat)
