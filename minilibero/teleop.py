import time

import cv2
import numpy as np

from minilibero.collect import EXTRA_STEPS
from minilibero.env import MiniLiberoEnv
from minilibero.recorder import DatasetWriter, Episode

MOVE_KEYS = {
    "w": (0, -1),
    "s": (0, 1),
    "a": (1, -1),
    "d": (1, 1),
    "r": (2, 1),
    "f": (2, -1),
    "z": (5, 1),
    "x": (5, -1),
    "t": (3, 1),
    "g": (3, -1),
    "c": (4, 1),
    "v": (4, -1),
}
HELP = [
    "W/S: ra xa/lai gan  A/D: trai/phai  R/F: len/xuong",
    "Z/X: xoay co tay  T/G C/V: nghieng  SPACE: gripper",
    "Q: bo demo  ESC: thoat",
]
KEY_ESC = 27
KEY_SPACE = 32
HOLD_SECONDS = 0.15


class KeyboardTeleop:
    def __init__(self, pos_speed=0.5, rot_speed=0.4):
        self.pos_speed = pos_speed
        self.rot_speed = rot_speed
        self.reset()

    def reset(self):
        self.last_press = {}
        self.gripper = -1.0

    def handle(self, key):
        if key == KEY_SPACE:
            self.gripper = -self.gripper
            return
        char = chr(key).lower() if 0 <= key < 256 else ""
        if char in MOVE_KEYS:
            self.last_press[char] = time.time()

    def act(self, obs=None):
        now = time.time()
        action = np.zeros(7)
        for char, when in self.last_press.items():
            if now - when <= HOLD_SECONDS:
                axis, sign = MOVE_KEYS[char]
                action[axis] += sign * (self.pos_speed if axis < 3 else self.rot_speed)
        action[6] = self.gripper
        return action


def _canvas(obs, cameras, scale, lines):
    image = np.concatenate([obs[f"{c}_rgb"] for c in cameras], axis=1)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    for i, line in enumerate(lines):
        y = 22 + 20 * i
        cv2.putText(image, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def teleop(task, out, num_demos=50, image_size=128, view_size=320, seed=0):
    record_env = MiniLiberoEnv(task, image_size=image_size)
    view_renderer = None
    if view_size != image_size:
        import mujoco

        view_renderer = mujoco.Renderer(record_env.model, view_size, view_size)
    device = KeyboardTeleop()
    window = "MiniLibero teleop"
    cv2.namedWindow(window)
    dt = 1.0 / record_env.control_freq
    attempt = 0
    with DatasetWriter(out, record_env) as writer:
        while writer.count < num_demos:
            obs = record_env.reset(seed=seed + attempt)
            attempt += 1
            device.reset()
            episode = Episode()
            remaining = None
            quit_all = False
            while True:
                tick = time.time()
                view = obs
                if view_renderer is not None:
                    view = {}
                    for cam in record_env.cameras:
                        view_renderer.update_scene(record_env.data, camera=cam)
                        view[f"{cam}_rgb"] = view_renderer.render()
                status = f"{record_env.task.language} | demo {writer.count}/{num_demos} | buoc {len(episode)}"
                cv2.imshow(window, _canvas(view, record_env.cameras, 1, [status] + HELP))
                key = cv2.waitKey(max(1, int((dt - (time.time() - tick)) * 1000)))
                if key == KEY_ESC:
                    quit_all = True
                    break
                if key == ord("q"):
                    print("Bo demo nay")
                    break
                if key != -1:
                    device.handle(key & 0xFF)
                action = device.act()
                state = record_env.get_state()
                next_obs, reward, _, info = record_env.step(action)
                episode.add(obs, state, action, reward)
                obs = next_obs
                if info["success"] and remaining is None:
                    remaining = EXTRA_STEPS
                if remaining is not None:
                    remaining -= 1
                    if remaining <= 0:
                        name = writer.write(episode, True)
                        print(f"Da luu {name} ({len(episode)} buoc)")
                        break
                if len(episode) >= record_env.task.max_steps * 3:
                    print("Qua so buoc toi da, bo demo nay")
                    break
            if quit_all:
                break
    cv2.destroyAllWindows()
    record_env.close()
