import math
from collections import deque

import numpy as np

from libero_sim.policies import Policy


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return quat[:3] * 2.0 * math.acos(quat[3]) / den


def gripper_to_libero(value):
    return -np.sign(2.0 * np.asarray(value) - 1.0)


class ChunkPolicy(Policy):
    replan = 5

    def reset(self, task):
        self.queue = deque()

    def predict(self, obs, task):
        raise NotImplementedError

    def act(self, obs, task):
        if not self.queue:
            self.queue.extend(np.asarray(self.predict(obs, task))[: self.replan])
        return self.queue.popleft()
