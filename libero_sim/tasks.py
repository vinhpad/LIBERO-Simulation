import os
from dataclasses import dataclass

import numpy as np
import torch

from libero.libero import benchmark

from libero_sim.paths import read_libero_config

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclass
class TaskInfo:
    suite: str
    task_id: int
    name: str
    language: str
    bddl_file: str
    init_states_file: str
    demo_file: str


def get_suite(suite):
    table = benchmark.get_benchmark_dict()
    if suite not in table:
        raise ValueError(f"Suite không hợp lệ: {suite}. Chọn một trong {sorted(table)}")
    return table[suite]()


def _task_info(suite, bench, task_id, paths):
    task = bench.get_task(task_id)
    return TaskInfo(
        suite=suite,
        task_id=task_id,
        name=task.name,
        language=task.language,
        bddl_file=os.path.join(paths["bddl_files"], task.problem_folder, task.bddl_file),
        init_states_file=os.path.join(paths["init_states"], task.problem_folder, task.init_states_file),
        demo_file=os.path.join(paths["datasets"], bench.get_task_demonstration(task_id)),
    )


def get_task(suite, task_id):
    bench = get_suite(suite)
    if not 0 <= task_id < bench.n_tasks:
        raise ValueError(f"task_id phải trong [0, {bench.n_tasks - 1}]")
    return _task_info(suite, bench, task_id, read_libero_config())


def list_tasks(suite):
    bench = get_suite(suite)
    paths = read_libero_config()
    return [_task_info(suite, bench, i, paths) for i in range(bench.n_tasks)]


def load_init_states(task):
    states = torch.load(task.init_states_file, weights_only=False)
    return np.asarray(states)


def max_steps(suite):
    return MAX_STEPS.get(suite, 600)
