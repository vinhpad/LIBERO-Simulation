import json
import os

import h5py
import numpy as np

OBS_KEYS = ("joint_states", "gripper_states", "ee_pos", "ee_ori", "ee_quat", "ee_states", "object_states")


class Episode:
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.obs = {}

    def add(self, obs, state, action, reward):
        self.states.append(state)
        self.actions.append(np.asarray(action, dtype=np.float64))
        self.rewards.append(reward)
        for key, value in obs.items():
            if key in OBS_KEYS or key.endswith("_rgb"):
                self.obs.setdefault(key, []).append(value)

    def __len__(self):
        return len(self.actions)


class DatasetWriter:
    def __init__(self, path, env):
        self.path = path
        self.env = env
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        self.file = h5py.File(path, "a")
        self.data = self.file.require_group("data")
        self.count = len([k for k in self.data.keys() if k.startswith("demo_")])
        self.total = int(self.data.attrs.get("total", 0))
        attrs = self.data.attrs
        attrs["env_name"] = "MiniLibero"
        attrs["env_args"] = json.dumps(env.env_args())
        attrs["problem_info"] = env.problem_info()
        attrs["language_instruction"] = env.task.language
        attrs["task_name"] = env.task.name
        attrs["macros_image_convention"] = "opencv"
        attrs["tag"] = "minilibero-v1"

    def write(self, episode, success):
        name = f"demo_{self.count}"
        group = self.data.create_group(name)
        n = len(episode)
        rewards = np.asarray(episode.rewards, dtype=np.uint8)
        dones = np.zeros(n, dtype=np.uint8)
        dones[-1] = 1
        group.create_dataset("actions", data=np.stack(episode.actions))
        group.create_dataset("states", data=np.stack(episode.states))
        group.create_dataset("rewards", data=rewards)
        group.create_dataset("dones", data=dones)
        obs_group = group.create_group("obs")
        for key, values in episode.obs.items():
            array = np.stack(values)
            if key.endswith("_rgb"):
                obs_group.create_dataset(key, data=array, compression="gzip", compression_opts=4)
            else:
                obs_group.create_dataset(key, data=array)
        robot_states = [np.stack(episode.obs[k]) for k in ("gripper_states", "ee_pos", "ee_quat")]
        group.create_dataset("robot_states", data=np.concatenate(robot_states, axis=1))
        group.attrs["num_samples"] = n
        group.attrs["success"] = bool(success)
        group.attrs["model_file"] = self.env.xml
        group.attrs["init_state"] = episode.states[0]
        self.count += 1
        self.total += n
        self.data.attrs["num_demos"] = self.count
        self.data.attrs["total"] = self.total
        self.file.flush()
        return name

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
