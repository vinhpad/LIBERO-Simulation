import numpy as np

from minilibero.controller import mat_to_rotvec, rotvec_to_mat
from minilibero.env import DOWN

APPROACH_HEIGHT = 0.12
LIFT_HEIGHT = 0.15


def _wrap_quarter(angle):
    return (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4


def _yaw(quat):
    w, x, y, z = quat
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class ScriptedPickPlace:
    def __init__(self, env, pairs=None, noise=0.0, rng=None, max_speed=0.6):
        self.env = env
        self.pairs = pairs or [(a, b) for _, a, b in env.task.goal]
        self.noise = noise
        self.rng = rng or np.random.default_rng()
        self.max_speed = max_speed
        self.reset()

    def reset(self):
        self.pair_index = 0
        self.phase = 0
        self.wait = 0
        self.offset = self.rng.normal(0, self.noise, 3) * np.array([1, 1, 0.3])
        self.done = False

    def _goal_mat(self, yaw):
        return rotvec_to_mat(np.array([0.0, 0.0, yaw])) @ DOWN

    def _source_target(self):
        source, target = self.pairs[self.pair_index]
        spec_s = self.env.task.objects_by_name[source]
        spec_t = self.env.task.objects_by_name[target]
        ps, qs = self.env.object_pose(source)
        pt, _ = self.env.object_pose(target)
        return spec_s, spec_t, ps, qs, pt

    def _place_xy(self, spec_t, pt):
        if self.pair_index > 0 and spec_t.kind == "plate":
            return pt[:2] + np.array([0.0, 0.035 if self.pair_index % 2 else -0.035])
        if spec_t.kind == "plate" and len(self.pairs) > 1:
            return pt[:2] + np.array([0.0, -0.035])
        return pt[:2]

    def act(self, obs):
        ee_pos, ee_ori = obs["ee_pos"], obs["ee_ori"]
        ee_mat = rotvec_to_mat(ee_ori)
        spec_s, spec_t, ps, qs, pt = self._source_target()
        yaw = _wrap_quarter(_yaw(qs)) if spec_s.kind == "cube" else 0.0
        grasp = ps + self.offset
        grasp[2] = ps[2] + 0.008
        place_xy = self._place_xy(spec_t, pt)
        place_z = pt[2] + (spec_t.size[2] * 2 - spec_t.half_height if spec_t.kind == "basket" else spec_t.half_height) + spec_s.half_height + 0.02
        gripper = -1.0
        if self.phase == 0:
            goal = np.array([grasp[0], grasp[1], ps[2] + APPROACH_HEIGHT])
            reached = np.linalg.norm(goal - ee_pos) < 0.015
        elif self.phase == 1:
            goal = grasp
            reached = np.linalg.norm(goal - ee_pos) < 0.008
        elif self.phase == 2:
            goal, gripper = grasp, 1.0
            self.wait += 1
            reached = self.wait > 8
        elif self.phase == 3:
            goal, gripper = np.array([ee_pos[0], ee_pos[1], LIFT_HEIGHT + spec_s.half_height]), 1.0
            reached = ee_pos[2] > LIFT_HEIGHT
        elif self.phase == 4:
            goal, gripper = np.array([place_xy[0], place_xy[1], max(LIFT_HEIGHT, place_z + 0.08)]), 1.0
            reached = np.linalg.norm(goal[:2] - ee_pos[:2]) < 0.01
        elif self.phase == 5:
            goal, gripper = np.array([place_xy[0], place_xy[1], place_z]), 1.0
            reached = np.linalg.norm(goal - ee_pos) < 0.01
        elif self.phase == 6:
            goal = np.array([place_xy[0], place_xy[1], place_z])
            self.wait += 1
            reached = self.wait > 6
        else:
            goal = np.array([ee_pos[0], ee_pos[1], LIFT_HEIGHT + 0.05])
            reached = ee_pos[2] > LIFT_HEIGHT
        delta = (goal - ee_pos) / 0.05
        speed = np.linalg.norm(delta)
        if speed > self.max_speed:
            delta *= self.max_speed / speed
        rot = mat_to_rotvec(self._goal_mat(yaw) @ ee_mat.T) / 0.5
        action = np.concatenate([delta * 1.5, np.clip(rot, -0.6, 0.6), [gripper]])
        if reached:
            self.wait = 0 if self.phase in (2, 6) else self.wait
            self.phase += 1
            if self.phase > 7:
                self.pair_index += 1
                if self.pair_index >= len(self.pairs):
                    self.done = True
                    self.pair_index -= 1
                    self.phase = 7
                else:
                    self.phase = 0
                    self.offset = self.rng.normal(0, self.noise, 3) * np.array([1, 1, 0.3])
        return np.clip(action, -1.0, 1.0)
