import time

import numpy as np

from minilibero.env import MiniLiberoEnv
from minilibero.recorder import DatasetWriter, Episode
from minilibero.scripted import ScriptedPickPlace
from minilibero.video import save_video, tile

EXTRA_STEPS = 10


def run_episode(env, policy, seed, frames=None):
    obs = env.reset(seed=seed)
    policy.reset()
    episode = Episode()
    success = False
    remaining = None
    for _ in range(env.task.max_steps):
        action = policy.act(obs)
        state = env.get_state()
        next_obs, reward, done, info = env.step(action)
        episode.add(obs, state, action, reward)
        if frames is not None:
            frames.append(tile(obs, env.cameras))
        obs = next_obs
        if info["success"] and remaining is None:
            success = True
            remaining = EXTRA_STEPS
        if remaining is not None:
            remaining -= 1
            if remaining <= 0:
                break
    return episode, success


def collect_scripted(task, out, num_demos=50, image_size=128, noise=0.006, seed=0, max_attempts=None, video=None):
    env = MiniLiberoEnv(task, image_size=image_size)
    rng = np.random.default_rng(seed)
    policy = ScriptedPickPlace(env, noise=noise, rng=rng)
    max_attempts = max_attempts or num_demos * 3
    saved, attempts = 0, 0
    frames = [] if video else None
    start = time.time()
    with DatasetWriter(out, env) as writer:
        while saved < num_demos and attempts < max_attempts:
            episode, success = run_episode(env, policy, seed + attempts, frames if saved == 0 else None)
            attempts += 1
            if success:
                name = writer.write(episode, success)
                saved += 1
                print(f"{name}: {len(episode)} buoc, {time.time() - start:.1f}s")
            else:
                print(f"lan thu {attempts} that bai, bo qua")
    env.close()
    if video and frames:
        save_video(video, frames, env.control_freq)
    print(f"Da luu {saved}/{attempts} demo vao {out}")
    return saved
