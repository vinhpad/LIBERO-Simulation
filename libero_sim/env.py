import numpy as np

from libero.libero.envs import OffScreenRenderEnv

DUMMY_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
CAMERAS = ("agentview", "robot0_eye_in_hand")


def make_env(task, resolution=256, cameras=CAMERAS, seed=0, **kwargs):
    env = OffScreenRenderEnv(
        bddl_file_name=task.bddl_file,
        camera_names=list(cameras),
        camera_heights=resolution,
        camera_widths=resolution,
        **kwargs,
    )
    env.seed(seed)
    return env


def reset_env(env, init_state=None, settle_steps=10):
    obs = env.reset()
    if init_state is not None:
        obs = env.set_init_state(init_state)
    for _ in range(settle_steps):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    return obs


def flip(image):
    return np.ascontiguousarray(image[::-1, ::-1])


def camera_frame(obs, camera="agentview"):
    return flip(obs[f"{camera}_image"])


def tiled_frame(obs, cameras=CAMERAS):
    return np.concatenate([camera_frame(obs, c) for c in cameras if f"{c}_image" in obs], axis=1)


def proprio(obs):
    return np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]])
