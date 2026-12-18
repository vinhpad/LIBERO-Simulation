import io

import json_numpy
import numpy as np
import requests
from PIL import Image

from libero_sim.env import camera_frame
from libero_sim.models.common import gripper_to_libero
from libero_sim.policies import Policy


class OpenVLAPolicy(Policy):
    resolution = 256

    def __init__(self, host="localhost", port=8000, center_crop=True, size=224):
        self.url = f"http://{host}:{port}/act"
        self.center_crop = str(center_crop).lower() not in ("0", "false", "no")
        self.size = int(size)

    def preprocess(self, obs):
        buffer = io.BytesIO()
        Image.fromarray(camera_frame(obs, "agentview")).save(buffer, "JPEG")
        image = Image.open(buffer).convert("RGB").resize((self.size, self.size), Image.LANCZOS)
        if self.center_crop:
            side = int(round(self.size * 0.9**0.5))
            start = (self.size - side) // 2
            image = image.crop((start, start, start + side, start + side))
            image = image.resize((self.size, self.size), Image.BILINEAR)
        return np.asarray(image)

    def act(self, obs, task):
        payload = {"image": self.preprocess(obs), "instruction": task.language, "unnorm_key": task.suite}
        response = requests.post(self.url, data=json_numpy.dumps(payload), timeout=120)
        response.raise_for_status()
        action = np.asarray(json_numpy.loads(response.text), dtype=np.float32)
        action[-1] = gripper_to_libero(action[-1])
        return action
