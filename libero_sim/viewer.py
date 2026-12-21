import os
import time

import cv2
import numpy as np

from libero_sim.env import make_env, reset_env, tiled_frame
from libero_sim.tasks import load_init_states, max_steps

KEY_ESC = 27
KEY_SPACE = 32
HELP = "SPACE: dung/chay   N: episode moi   ESC: thoat"


def _overlay(frame, lines, scale):
    image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    for i, line in enumerate(lines):
        y = 22 + 20 * i
        cv2.putText(image, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def _init_states(task):
    if task.init_states_file and os.path.exists(task.init_states_file):
        return load_init_states(task)
    return None


def view(task, policy, episodes=1, resolution=256, scale=2, realtime=True, horizon=None, seed=0):
    env = make_env(task, resolution=resolution, seed=seed)
    init_states = _init_states(task)
    horizon = horizon or max_steps(task.suite)
    dt = 1.0 / env.env.control_freq
    window = "LIBERO view"
    cv2.namedWindow(window)
    try:
        ep = 0
        while ep < episodes:
            init_state = None if init_states is None else init_states[ep % len(init_states)]
            obs = reset_env(env, init_state)
            policy.reset(task)
            paused = False
            status = "dang chay"
            t = 0
            while True:
                tick = time.time()
                lines = [task.language, f"episode {ep + 1}/{episodes}  buoc {t}/{horizon}  {status}", HELP]
                cv2.imshow(window, _overlay(tiled_frame(obs), lines, scale))
                key = cv2.waitKey(1 if not paused else 30)
                if key >= 0:
                    key &= 0xFF
                    if key == KEY_ESC:
                        return
                    if key == KEY_SPACE:
                        paused = not paused
                    if chr(key).lower() == "n":
                        break
                if paused or status != "dang chay":
                    continue
                obs, _, done, _ = env.step(np.clip(policy.act(obs, task), -1, 1))
                t += 1
                if done or env.check_success():
                    status = "THANH CONG"
                    print(f"Episode {ep}: THÀNH CÔNG sau {t} bước")
                elif t >= horizon:
                    status = "het buoc"
                    print(f"Episode {ep}: thất bại sau {t} bước")
                if realtime:
                    time.sleep(max(0.0, dt - (time.time() - tick)))
            ep += 1
    finally:
        cv2.destroyAllWindows()
        env.close()
