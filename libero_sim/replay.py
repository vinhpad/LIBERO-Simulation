import numpy as np

from libero_sim.dataset import DemoFile
from libero_sim.env import make_env, reset_env, tiled_frame
from libero_sim.video import VideoWriter


def replay_demo(task, demo_path, demo_index=0, mode="actions", resolution=256, video_path=None):
    with DemoFile(demo_path) as demos:
        demo = demos.demo(demo_index)
    env = make_env(task, resolution=resolution)
    writer = VideoWriter(video_path) if video_path else None
    errors = []
    success = False
    try:
        obs = reset_env(env, demo["states"][0], settle_steps=0)
        if writer:
            writer.add(tiled_frame(obs))
        for t, action in enumerate(demo["actions"]):
            if mode == "states":
                obs = env.regenerate_obs_from_state(demo["states"][t])
            else:
                obs, _, _, _ = env.step(action)
                if t + 1 < len(demo["states"]):
                    errors.append(float(np.linalg.norm(env.get_sim_state() - demo["states"][t + 1])))
            if writer:
                writer.add(tiled_frame(obs))
            if env.check_success():
                success = True
                if mode == "actions":
                    break
    finally:
        env.close()
    if writer:
        writer.save()
    return {
        "success": success,
        "steps": len(demo["actions"]),
        "mean_state_error": float(np.mean(errors)) if errors else 0.0,
        "video": str(video_path) if video_path else None,
    }
