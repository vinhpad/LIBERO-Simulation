import time

import numpy as np

from libero_sim.env import make_env, reset_env
from libero_sim.tasks import load_init_states, max_steps


def view(task, policy, episodes=1, realtime=True):
    import mujoco.viewer

    env = make_env(task, resolution=getattr(policy, "resolution", None) or 128)
    init_states = load_init_states(task)
    dt = 1.0 / env.env.control_freq
    try:
        with mujoco.viewer.launch_passive(env.sim.model._model, env.sim.data._data) as handle:
            for ep in range(episodes):
                obs = reset_env(env, init_states[ep % len(init_states)])
                policy.reset(task)
                for _ in range(max_steps(task.suite)):
                    if not handle.is_running():
                        return
                    tick = time.time()
                    obs, _, done, _ = env.step(np.clip(policy.act(obs, task), -1, 1))
                    handle.sync()
                    if done or env.check_success():
                        print(f"Episode {ep}: THÀNH CÔNG")
                        break
                    if realtime:
                        time.sleep(max(0.0, dt - (time.time() - tick)))
    finally:
        env.close()
