import json

import h5py
import numpy as np

from minilibero.env import MiniLiberoEnv
from minilibero.video import save_video, tile


def load_demo(path, demo):
    with h5py.File(path, "r") as f:
        attrs = f["data"].attrs
        task = attrs["task_name"]
        env_args = json.loads(attrs["env_args"])
        group = f[f"data/demo_{demo}"]
        return task, env_args, group["states"][()], group["actions"][()]


def replay(path, demo=0, mode="actions", video=None, image_size=None):
    task, env_args, states, actions = load_demo(path, demo)
    env = MiniLiberoEnv(task, image_size=image_size or env_args["image_size"], render=video is not None)
    obs = env.reset(state=states[0])
    frames = []
    success = False
    errors = []
    for t, action in enumerate(actions):
        if mode == "states":
            env.set_state(states[t])
            obs = env.observe()
        elif t > 0:
            errors.append(np.abs(env.get_state()[1:] - states[t][1:]).max())
        if video:
            frames.append(tile(obs, env.cameras))
        if mode == "states":
            success = success or env.check_success()
        else:
            obs, _, _, info = env.step(action)
            success = success or info["success"]
    if video:
        save_video(video, frames, env.control_freq)
    env.close()
    if errors:
        print(f"Sai lech trang thai lon nhat so voi demo: {max(errors):.2e}")
    print(f"demo_{demo} ({task}, {len(actions)} buoc, mode={mode}): {'THANH CONG' if success else 'THAT BAI'}")
    return success


def inspect(path):
    with h5py.File(path, "r") as f:
        data = f["data"]
        for key, value in data.attrs.items():
            text = str(value)
            print(f"{key}: {text[:200]}")
        demos = sorted(data.keys(), key=lambda k: int(k.split("_")[1]))
        lengths = [data[d]["actions"].shape[0] for d in demos]
        print(f"{len(demos)} demo, do dai min/mean/max = {min(lengths)}/{np.mean(lengths):.1f}/{max(lengths)}")
        first = data[demos[0]]

        def show(name, obj):
            if hasattr(obj, "shape"):
                print(f"  {demos[0]}/{name}: {obj.shape} {obj.dtype}")

        first.visititems(show)
