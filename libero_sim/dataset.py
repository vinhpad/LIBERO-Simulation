import json
from pathlib import Path

import h5py
import numpy as np

from libero_sim.paths import dataset_dir

HF_REPO = "yifengzhu-hf/LIBERO-datasets"


def download(suite, task_names=None, target=None):
    from huggingface_hub import hf_hub_download, snapshot_download

    target = Path(target or dataset_dir())
    target.mkdir(parents=True, exist_ok=True)
    if task_names:
        paths = []
        for name in task_names:
            paths.append(hf_hub_download(HF_REPO, f"{suite}/{name}_demo.hdf5", repo_type="dataset", local_dir=target))
        return paths
    snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=[f"{suite}/*"], local_dir=target)
    return sorted(str(p) for p in (target / suite).glob("*.hdf5"))


class DemoFile:
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Không thấy file demo: {self.path}. Tải bằng: python -m libero_sim download")
        self.file = h5py.File(self.path, "r")
        self.data = self.file["data"]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.file.close()

    @property
    def demo_keys(self):
        return sorted(self.data.keys(), key=lambda k: int(k.split("_")[-1]))

    @property
    def problem_info(self):
        return json.loads(self.data.attrs.get("problem_info", "{}"))

    @property
    def env_args(self):
        return json.loads(self.data.attrs.get("env_args", "{}"))

    @property
    def bddl_file_name(self):
        return self.data.attrs.get("bddl_file_name", "")

    def demo(self, index):
        group = self.data[f"demo_{index}"]
        return {
            "actions": np.asarray(group["actions"]),
            "states": np.asarray(group["states"]),
            "rewards": np.asarray(group["rewards"]),
            "dones": np.asarray(group["dones"]),
            "agentview_rgb": np.asarray(group["obs/agentview_rgb"])[:, ::-1, ::-1],
            "eye_in_hand_rgb": np.asarray(group["obs/eye_in_hand_rgb"])[:, ::-1, ::-1],
        }

    def summary(self):
        lengths = [self.data[k]["actions"].shape[0] for k in self.demo_keys]
        return {
            "file": str(self.path),
            "language": self.problem_info.get("language_instruction", ""),
            "num_demos": len(lengths),
            "min_len": int(min(lengths)),
            "mean_len": float(np.mean(lengths)),
            "max_len": int(max(lengths)),
        }
