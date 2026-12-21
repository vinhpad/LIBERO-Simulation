import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from minilibero.env import MiniLiberoEnv
from minilibero.tasks import TASKS, get_task

__all__ = ["MiniLiberoEnv", "TASKS", "get_task"]
