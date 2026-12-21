import numpy as np

from libero_sim.custom import goal_predicates
from libero_sim.policies import Policy

GRASP_OFFSETS = {
    "bowl": np.array([0.0, 0.04, 0.02]),
}
DEFAULT_GRASP_OFFSET = np.array([0.0, 0.0, 0.0])
PLACE_PREDICATES = ("on", "in")


def grasp_offset(name, table):
    for key, offset in table.items():
        if key in name:
            return offset
    return DEFAULT_GRASP_OFFSET


class PickPlacePolicy(Policy):
    def __init__(
        self,
        source=None,
        target=None,
        hover=0.12,
        place_height=0.06,
        gain=12.0,
        tolerance=0.01,
        close_steps=12,
        open_steps=10,
        noise=0.0,
        seed=0,
        grasp_offsets=None,
        idle_steps=10,
    ):
        self.source = source
        self.target = target
        self.hover = hover
        self.place_height = place_height
        self.gain = gain
        self.tolerance = tolerance
        self.close_steps = close_steps
        self.open_steps = open_steps
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.grasp_offsets = GRASP_OFFSETS if grasp_offsets is None else grasp_offsets
        self.idle_steps = idle_steps

    def reset(self, task):
        if self.source is None or self.target is None:
            for predicate in goal_predicates(task):
                if predicate[0].lower() in PLACE_PREDICATES and len(predicate) == 3:
                    self.source = self.source or predicate[1]
                    self.target = self.target or predicate[2]
                    break
        if self.source is None or self.target is None:
            raise ValueError("Không tìm thấy mục tiêu (On A B) trong BDDL, hãy truyền source và target")
        self.phase = 0
        self.counter = 0
        self.t = 0
        self.grasp_point = None
        self.jitter = self.rng.normal(0.0, self.noise, size=3) if self.noise else np.zeros(3)

    def _waypoints(self, obs):
        src = obs[f"{self.source}_pos"]
        dst = obs[f"{self.target}_pos"]
        if self.grasp_point is None:
            self.offset = grasp_offset(self.source, self.grasp_offsets) + self.jitter
            self.grasp_point = src + self.offset
        grasp = self.grasp_point
        above_src = grasp + np.array([0, 0, self.hover])
        place = dst + np.array([self.offset[0], self.offset[1], self.place_height])
        above_dst = place + np.array([0, 0, self.hover])
        return [
            (above_src, -1, 0),
            (grasp, -1, 0),
            (grasp, 1, self.close_steps),
            (above_src, 1, 0),
            (above_dst, 1, 0),
            (place, 1, 0),
            (place, -1, self.open_steps),
            (above_dst, -1, 0),
        ]

    def done(self):
        return self.phase >= 8

    def act(self, obs, task):
        self.t += 1
        if self.t <= self.idle_steps:
            return np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        eef = obs["robot0_eef_pos"]
        waypoints = self._waypoints(obs)
        if self.done():
            target, gripper, _ = waypoints[-1]
        else:
            target, gripper, hold = waypoints[self.phase]
            reached = np.linalg.norm(target - eef) < self.tolerance
            if hold:
                self.counter += 1
                if self.counter >= hold:
                    self.phase += 1
                    self.counter = 0
            elif reached:
                self.phase += 1
        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip((target - eef) * self.gain, -1.0, 1.0)
        action[6] = gripper
        return action
