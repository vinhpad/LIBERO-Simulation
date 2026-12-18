import numpy as np
from openpi_client import image_tools
from openpi_client.websocket_client_policy import WebsocketClientPolicy

from libero_sim.env import camera_frame
from libero_sim.models.common import ChunkPolicy, quat2axisangle


class PiPolicy(ChunkPolicy):
    resolution = 256

    def __init__(self, host="localhost", port=8000, replan=5, size=224):
        self.client = WebsocketClientPolicy(host, int(port))
        self.replan = int(replan)
        self.size = int(size)

    def image(self, obs, camera):
        image = image_tools.resize_with_pad(camera_frame(obs, camera), self.size, self.size)
        return image_tools.convert_to_uint8(image)

    def predict(self, obs, task):
        state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]])
        element = {
            "observation/image": self.image(obs, "agentview"),
            "observation/wrist_image": self.image(obs, "robot0_eye_in_hand"),
            "observation/state": state,
            "prompt": task.language,
        }
        return self.client.infer(element)["actions"]
