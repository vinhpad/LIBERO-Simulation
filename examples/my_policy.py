import numpy as np

from libero_sim.env import camera_frame, proprio
from libero_sim.policies import Policy


class MyPolicy(Policy):
    def __init__(self, checkpoint=None):
        self.checkpoint = checkpoint
        self.model = None

    def reset(self, task):
        self.instruction = task.language

    def predict(self, agentview, wrist, state, instruction):
        return np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)

    def act(self, obs, task):
        agentview = camera_frame(obs, "agentview")
        wrist = camera_frame(obs, "robot0_eye_in_hand")
        return self.predict(agentview, wrist, proprio(obs), self.instruction)
