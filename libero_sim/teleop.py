import time

import cv2
import numpy as np

from libero_sim.collect import Episode, RawDemoWriter, success_countdown
from libero_sim.env import make_env, reset_env, tiled_frame

MOVE_KEYS = {
    "w": (0, -1),
    "s": (0, 1),
    "a": (1, 1),
    "d": (1, -1),
    "r": (2, 1),
    "f": (2, -1),
    "z": (3, 1),
    "x": (3, -1),
    "t": (4, 1),
    "g": (4, -1),
    "c": (5, 1),
    "v": (5, -1),
}
HELP = [
    "W/S: tien/lui   A/D: trai/phai   R/F: len/xuong",
    "Z/X T/G C/V: xoay   SPACE: dong/mo gripper",
    "Q: bo demo nay   ESC: thoat",
]
KEY_ESC = 27
KEY_SPACE = 32
HOLD_SECONDS = 0.15


class KeyboardTeleop:
    def __init__(self, pos_speed=0.6, rot_speed=0.4):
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

    def action(self):
        now = time.time()
        action = np.zeros(7, dtype=np.float32)
        for char, when in self.last_press.items():
            if now - when <= HOLD_SECONDS:
                axis, sign = MOVE_KEYS[char]
                action[axis] += sign * (self.pos_speed if axis < 3 else self.rot_speed)
        action[6] = self.gripper
        return action


def _overlay(frame, lines, scale):
    image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for i, line in enumerate(lines):
        y = 22 + 20 * i
        cv2.putText(image, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def teleop(task, out, num_demos=50, resolution=256, scale=2, pos_speed=0.6, rot_speed=0.4, horizon=2000, seed=0):
    env = make_env(task, resolution=resolution)
    device = KeyboardTeleop(pos_speed, rot_speed)
    window = "LIBERO teleop"
    cv2.namedWindow(window)
    dt = 1.0 / env.env.control_freq
    attempt = 0
    try:
        with RawDemoWriter(out, env, task) as writer:
            print(f"Task: {task.language}\nFile: {out} (đang có {writer.count} demo)")
            while writer.count < num_demos:
                env.seed(seed + writer.count + attempt)
                attempt += 1
                obs = reset_env(env, settle_steps=10)
                device.reset()
                episode = Episode(env)
                hold = -1
                status = None
                while status is None:
                    tick = time.time()
                    lines = [f"{task.language}", f"demo {writer.count}/{num_demos}  buoc {len(episode)}  gripper {'DONG' if device.gripper > 0 else 'MO'}"] + HELP
                    cv2.imshow(window, _overlay(tiled_frame(obs), lines, scale))
                    key = cv2.waitKey(1)
                    if key == KEY_ESC:
                        status = "quit"
                        break
                    if key >= 0 and chr(key & 0xFF).lower() == "q":
                        status = "discard"
                        break
                    if key >= 0:
                        device.handle(key & 0xFF)
                    obs, _, _, _ = episode.step(device.action())
                    hold = success_countdown(env, hold)
                    if hold == 0:
                        status = "success"
                    elif len(episode) >= horizon:
                        status = "discard"
                    time.sleep(max(0.0, dt - (time.time() - tick)))
                if status == "success":
                    n = writer.add(episode)
                    print(f"THÀNH CÔNG: lưu demo {n}/{num_demos} ({len(episode)} bước)")
                elif status == "discard":
                    print("Bỏ demo, làm lại")
                else:
                    break
            total = writer.count
    finally:
        cv2.destroyAllWindows()
        env.close()
    print(f"Đã có {total} demo trong {out}")
    return total
