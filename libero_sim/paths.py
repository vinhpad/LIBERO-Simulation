import importlib.util
import os
from pathlib import Path

import yaml

CONFIG_DIR = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
CONFIG_FILE = CONFIG_DIR / "config.yaml"
DEFAULT_DATASET_DIR = Path(os.environ.get("LIBERO_DATASET_DIR", Path.cwd() / "datasets"))


def _libero_root():
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Chưa cài LIBERO. Chạy: bash scripts/install.sh")
    return Path(list(spec.submodule_search_locations)[0]) / "libero"


def ensure_libero_config(dataset_dir=None, overwrite=False):
    if CONFIG_FILE.exists() and not overwrite:
        with open(CONFIG_FILE) as f:
            Path(yaml.safe_load(f)["datasets"]).mkdir(parents=True, exist_ok=True)
        return CONFIG_FILE
    root = _libero_root()
    dataset_dir = Path(dataset_dir or DEFAULT_DATASET_DIR).expanduser().resolve()
    config = {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(dataset_dir),
        "assets": str(root / "assets"),
    }
    dataset_dir.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        yaml.safe_dump(config, f)
    return CONFIG_FILE


def read_libero_config():
    ensure_libero_config()
    with open(CONFIG_FILE) as f:
        return yaml.safe_load(f)


def dataset_dir():
    return Path(read_libero_config()["datasets"])
