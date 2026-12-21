import time
from dataclasses import dataclass, field

import numpy as np

from libero_sim.env import make_env, reset_env, tiled_frame
from libero_sim.tasks import load_init_states, max_steps
from libero_sim.video import VideoWriter


@dataclass
class EpisodeResult:
    success: bool
    steps: int
    seconds: float
    frames: list = field(default_factory=list, repr=False)


def run_episode(env, task, policy, init_state=None, horizon=600, record=False):
    obs = reset_env(env, init_state)
    policy.reset(task)
    frames = [tiled_frame(obs)] if record else []
    start = time.time()
    success = False
    t = 0
    for t in range(1, horizon + 1):
        action = np.clip(np.asarray(policy.act(obs, task), dtype=np.float64), -1.0, 1.0)
        obs, _, done, _ = env.step(action)
        if record:
            frames.append(tiled_frame(obs))
        if done or env.check_success():
            success = True
            break
    return EpisodeResult(success=success, steps=t, seconds=time.time() - start, frames=frames)


def _video_tag(task):
    return task.name if task.suite == "custom" else f"{task.suite}_task{task.task_id:02d}"


def evaluate_task(task, policy, episodes=20, resolution=256, video_dir=None, horizon=None, seed=0, log=print):
    init_states = load_init_states(task) if task.init_states_file else [None]
    if not task.init_states_file:
        log("  Không có file init state, vật được đặt ngẫu nhiên theo BDDL")
    horizon = horizon or max_steps(task.suite)
    env = make_env(task, resolution=resolution, seed=seed)
    results = []
    try:
        for ep in range(episodes):
            init_state = init_states[ep % len(init_states)]
            result = run_episode(env, task, policy, init_state, horizon, record=video_dir is not None)
            results.append(result)
            if video_dir is not None:
                tag = "success" if result.success else "fail"
                writer = VideoWriter(f"{video_dir}/{_video_tag(task)}_ep{ep:02d}_{tag}.mp4")
                for frame in result.frames:
                    writer.add(frame)
                writer.save()
                result.frames = []
            log(f"  ep {ep:02d}: {'THÀNH CÔNG' if result.success else 'thất bại'} sau {result.steps} bước ({result.seconds:.1f}s)")
    finally:
        env.close()
    rate = float(np.mean([r.success for r in results])) if results else 0.0
    return rate, results
