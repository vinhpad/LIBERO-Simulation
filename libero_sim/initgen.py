from pathlib import Path

import numpy as np
import torch

from libero_sim.env import DUMMY_ACTION, make_env


def init_states_path(bddl_file, out_dir="tasks/init"):
    return Path(out_dir) / f"{Path(bddl_file).stem}.pruned_init"


def _object_speeds(env):
    inner = env.env
    speeds = []
    for name in inner.objects_dict:
        joints = inner.get_object(name).joints
        for joint in joints:
            addr = inner.sim.model.get_joint_qvel_addr(joint)
            qvel = np.atleast_1d(inner.sim.data.qvel[addr[0]:addr[1]] if isinstance(addr, tuple) else inner.sim.data.qvel[addr])
            speeds.append(float(np.linalg.norm(qvel[:3])))
    return max(speeds) if speeds else 0.0


def _objects_on_table(env, min_z):
    inner = env.env
    for name in inner.objects_dict:
        if inner.sim.data.body_xpos[inner.obj_body_id[name]][2] < min_z:
            return False
    return True


def generate_init_states(task, num=50, seed=0, settle_steps=20, max_speed=0.02, max_attempts=None, log=print):
    env = make_env(task, resolution=64, cameras=("agentview",), seed=seed)
    table_z = env.env.workspace_offset[2] - 0.05
    states = []
    attempts = 0
    max_attempts = max_attempts or num * 4
    try:
        while len(states) < num and attempts < max_attempts:
            attempts += 1
            env.reset()
            state = env.get_sim_state().copy()
            for _ in range(settle_steps):
                env.step(DUMMY_ACTION)
            speed = _object_speeds(env)
            reason = None
            if env.check_success():
                reason = "mục tiêu đã đạt sẵn"
            elif not _objects_on_table(env, table_z):
                reason = "vật rơi khỏi bàn"
            elif speed > max_speed:
                reason = f"vật chưa đứng yên ({speed:.3f} m/s)"
            if reason:
                log(f"  bỏ lần {attempts}: {reason}")
                continue
            states.append(state)
            log(f"  {len(states)}/{num}")
    finally:
        env.close()
    if len(states) < num:
        log(f"Chỉ được {len(states)}/{num} trạng thái sau {attempts} lần thử")
    return np.stack(states)


def save_init_states(states, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(states, path)
    return path
