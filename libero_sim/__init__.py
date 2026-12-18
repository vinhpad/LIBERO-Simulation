import os
import platform

if platform.system() == "Linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

from libero_sim.paths import ensure_libero_config

ensure_libero_config()

__all__ = ["ensure_libero_config"]
