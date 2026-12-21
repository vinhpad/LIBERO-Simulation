import json
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from libero_sim.env import DUMMY_ACTION

HOLD_AFTER_SUCCESS = 10
SKIP_FIRST_STEPS = 5


def problem_info(env):
    return {
        "problem_name": env.problem_name,
        "domain_name": env.domain_name,
        "language_instruction": env.language_instruction,
    }


def env_info(env, task):
    return {
        "bddl_file_name": task.bddl_file,
        "robots": ["Panda"],
        "controller": "OSC_POSE",
        "control_freq": int(env.env.control_freq),
    }


def success_countdown(env, hold):
    if not env.check_success():
        return -1
    return HOLD_AFTER_SUCCESS if hold < 0 else hold - 1


class Episode:
    def __init__(self, env):
        self.env = env
        self.states = []
        self.actions = []
        self.model_xml = env.sim.model.get_xml()
        self.init_state = env.get_sim_state().copy()

    def step(self, action):
        self.states.append(self.env.get_sim_state().copy())
        self.actions.append(np.asarray(action, dtype=np.float64).copy())
        return self.env.step(action)

    def __len__(self):
        return len(self.actions)


class RawDemoWriter:
    def __init__(self, path, env, task):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(self.path, "a")
        self.data = self.file.require_group("data")
        if "env" not in self.data.attrs:
            now = datetime.now()
            self.data.attrs["date"] = now.strftime("%Y-%m-%d")
            self.data.attrs["time"] = now.strftime("%H:%M:%S")
            self.data.attrs["env"] = type(env.env).__name__
            self.data.attrs["env_info"] = json.dumps(env_info(env, task))
            self.data.attrs["problem_info"] = json.dumps(problem_info(env))
            self.data.attrs["bddl_file_name"] = task.bddl_file
            self.data.attrs["bddl_file_content"] = Path(task.bddl_file).read_text()

    @property
    def count(self):
        return len([k for k in self.data.keys() if k.startswith("demo_")])

    def add(self, episode, **attrs):
        group = self.data.create_group(f"demo_{self.count}")
        group.attrs["model_file"] = episode.model_xml
        group.attrs["init_state"] = episode.init_state
        for key, value in attrs.items():
            group.attrs[key] = value
        group.create_dataset("states", data=np.stack(episode.states))
        group.create_dataset("actions", data=np.stack(episode.actions))
        self.file.flush()
        return self.count

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def collect_scripted(task, policy, out, num_demos=50, max_attempts=None, horizon=400, seed=0, log=print):
    from libero_sim.env import make_env, reset_env

    env = make_env(task, resolution=64, cameras=("agentview",))
    max_attempts = max_attempts or num_demos * 3
    attempts = 0
    started = time.time()
    try:
        with RawDemoWriter(out, env, task) as writer:
            while writer.count < num_demos and attempts < max_attempts:
                env.seed(seed + attempts)
                obs = reset_env(env, settle_steps=0)
                for _ in range(10):
                    obs, _, _, _ = env.step(DUMMY_ACTION)
                policy.reset(task)
                episode = Episode(env)
                hold = -1
                for _ in range(horizon):
                    obs, _, _, _ = episode.step(policy.act(obs, task))
                    hold = success_countdown(env, hold)
                    if hold == 0:
                        break
                attempts += 1
                if hold == 0:
                    n = writer.add(episode, seed=seed + attempts - 1)
                    log(f"[{attempts}] thành công, {len(episode)} bước -> đã lưu demo {n}/{num_demos}")
                else:
                    log(f"[{attempts}] thất bại, bỏ qua")
            total = writer.count
    finally:
        env.close()
    log(f"Xong: {total} demo sau {attempts} lần thử ({time.time() - started:.0f}s) -> {out}")
    return total


def _make_replay_env(raw, resolution):
    from libero_sim.custom import task_from_bddl
    from libero_sim.env import make_env

    bddl = Path(raw.attrs["bddl_file_name"])
    if not bddl.exists():
        bddl = Path(raw.file.filename).with_suffix(".bddl")
        bddl.write_text(raw.attrs["bddl_file_content"])
    task = task_from_bddl(bddl)
    env = make_env(task, resolution=resolution, cameras=("robot0_eye_in_hand", "agentview"))
    return task, env


def build_dataset(raw_path, out_path, resolution=128, only_success=True, log=print):
    import robosuite.macros as macros
    import robosuite.utils.transform_utils as T

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(raw_path, "r") as src, h5py.File(out_path, "w") as dst:
        raw = src["data"]
        task, env = _make_replay_env(raw, resolution)
        grp = dst.create_group("data")
        grp.attrs["env_name"] = raw.attrs["env"]
        grp.attrs["problem_info"] = raw.attrs["problem_info"]
        grp.attrs["macros_image_convention"] = macros.IMAGE_CONVENTION
        grp.attrs["bddl_file_name"] = raw.attrs["bddl_file_name"]
        grp.attrs["bddl_file_content"] = raw.attrs["bddl_file_content"]
        grp.attrs["tag"] = "libero-v1"
        env_kwargs = dict(json.loads(raw.attrs["env_info"]), camera_heights=resolution, camera_widths=resolution)
        grp.attrs["env_args"] = json.dumps(
            {
                "type": 1,
                "env_name": raw.attrs["env"],
                "problem_name": env.problem_name,
                "bddl_file": raw.attrs["bddl_file_name"],
                "env_kwargs": env_kwargs,
            }
        )
        keys = sorted([k for k in raw.keys() if k.startswith("demo_")], key=lambda k: int(k.split("_")[1]))
        total = 0
        kept = 0
        try:
            for key in keys:
                states = raw[key]["states"][()]
                actions = raw[key]["actions"][()]
                env.reset()
                obs = env.set_init_state(states[0])
                rec = {k: [] for k in ("agentview_rgb", "eye_in_hand_rgb", "gripper_states", "joint_states", "ee_states", "robot_states")}
                valid = []
                max_err = 0.0
                nq = env.sim.model.nq
                success = False
                for j, action in enumerate(actions):
                    obs, _, _, _ = env.step(action)
                    if j + 1 < len(states):
                        max_err = max(max_err, float(np.abs(states[j + 1][1 : nq + 1] - env.get_sim_state()[1 : nq + 1]).max()))
                    success = success or env.check_success()
                    if j < SKIP_FIRST_STEPS:
                        continue
                    valid.append(j)
                    rec["agentview_rgb"].append(obs["agentview_image"])
                    rec["eye_in_hand_rgb"].append(obs["robot0_eye_in_hand_image"])
                    rec["gripper_states"].append(obs["robot0_gripper_qpos"])
                    rec["joint_states"].append(obs["robot0_joint_pos"])
                    rec["ee_states"].append(np.hstack([obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"])]))
                    rec["robot_states"].append(env.env.get_robot_state_vector(obs))
                if only_success and not success:
                    log(f"{key}: replay không thành công (sai lệch qpos {max_err:.4f}), bỏ qua")
                    continue
                n = len(valid)
                ep = grp.create_group(f"demo_{kept}")
                obs_grp = ep.create_group("obs")
                ee = np.stack(rec["ee_states"])
                obs_grp.create_dataset("agentview_rgb", data=np.stack(rec["agentview_rgb"]))
                obs_grp.create_dataset("eye_in_hand_rgb", data=np.stack(rec["eye_in_hand_rgb"]))
                obs_grp.create_dataset("gripper_states", data=np.stack(rec["gripper_states"]))
                obs_grp.create_dataset("joint_states", data=np.stack(rec["joint_states"]))
                obs_grp.create_dataset("ee_states", data=ee)
                obs_grp.create_dataset("ee_pos", data=ee[:, :3])
                obs_grp.create_dataset("ee_ori", data=ee[:, 3:])
                ep.create_dataset("actions", data=actions[valid])
                ep.create_dataset("states", data=states[valid])
                ep.create_dataset("robot_states", data=np.stack(rec["robot_states"]))
                rewards = np.zeros(n, dtype=np.uint8)
                rewards[-1] = 1
                ep.create_dataset("rewards", data=rewards)
                ep.create_dataset("dones", data=rewards.copy())
                ep.attrs["num_samples"] = n
                ep.attrs["model_file"] = raw[key].attrs["model_file"]
                ep.attrs["init_state"] = states[valid[0]]
                total += n
                kept += 1
                log(f"{key} -> demo_{kept - 1}: {n} bước, sai lệch qpos tối đa {max_err:.4f}")
        finally:
            env.close()
        grp.attrs["num_demos"] = kept
        grp.attrs["total"] = total
    log(f"Đã tạo dataset: {out_path} ({kept}/{len(keys)} demo, {total} bước)")
    return out_path
