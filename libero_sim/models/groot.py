import msgpack
import msgpack_numpy
import numpy as np
import zmq

from libero_sim.env import camera_frame
from libero_sim.models.common import ChunkPolicy, gripper_to_libero, quat2axisangle

ACTION_KEYS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]


class Gr00tPolicy(ChunkPolicy):
    resolution = 256

    def __init__(self, host="localhost", port=5555, replan=8, timeout_ms=60000):
        self.replan = int(replan)
        self.socket = zmq.Context().socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
        self.socket.connect(f"tcp://{host}:{port}")

    def call(self, endpoint, data):
        self.socket.send(msgpack.packb({"endpoint": endpoint, "data": data}, default=msgpack_numpy.encode))
        reply = msgpack.unpackb(self.socket.recv(), object_hook=msgpack_numpy.decode, raw=False)
        if isinstance(reply, dict) and "error" in reply:
            raise RuntimeError(f"GR00T server: {reply['error']}")
        return reply

    def reset(self, task):
        super().reset(task)
        self.call("reset", {})

    def predict(self, obs, task):
        pose = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"])])
        observation = {
            "video.image": camera_frame(obs, "agentview")[None, None],
            "video.wrist_image": camera_frame(obs, "robot0_eye_in_hand")[None, None],
            "state.gripper": np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(1, 1, 2),
            "annotation.human.action.task_description": [task.language],
        }
        for key, value in zip(ACTION_KEYS[:6], pose):
            observation[f"state.{key}"] = np.array([[[value]]], dtype=np.float32)
        action, _ = self.call("get_action", {"observation": observation})
        chunk = np.concatenate([np.asarray(action[f"action.{k}"])[0] for k in ACTION_KEYS], axis=-1)
        chunk[:, -1] = gripper_to_libero(chunk[:, -1])
        return chunk
