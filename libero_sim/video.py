from pathlib import Path

import imageio.v2 as imageio
import numpy as np


class VideoWriter:
    def __init__(self, path, fps=20):
        self.path = Path(path)
        self.fps = fps
        self.frames = []

    def add(self, frame):
        self.frames.append(np.asarray(frame, dtype=np.uint8))

    def save(self):
        if not self.frames:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.suffix.lower() == ".gif":
            imageio.mimsave(self.path, self.frames, duration=1000 / self.fps, loop=0)
        else:
            imageio.mimsave(self.path, self.frames, fps=self.fps, macro_block_size=1)
        return self.path
