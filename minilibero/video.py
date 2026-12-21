import os

import imageio
import numpy as np


def tile(obs, cameras):
    return np.concatenate([obs[f"{c}_rgb"] for c in cameras], axis=1)


def save_video(path, frames, fps=20):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
    print(f"Video: {path}")
