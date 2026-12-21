from pathlib import Path

from libero.libero.envs.bddl_utils import robosuite_parse_problem

from libero_sim.tasks import TaskInfo


def parse_bddl(path):
    return robosuite_parse_problem(str(path))


def task_from_bddl(path, init_states_file=None):
    from libero_sim.initgen import init_states_path

    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Không thấy file BDDL: {path}")
    problem = parse_bddl(path)
    language = " ".join(problem["language_instruction"]) if isinstance(problem["language_instruction"], list) else problem["language_instruction"]
    return TaskInfo(
        suite="custom",
        task_id=0,
        name=path.stem,
        language=language,
        bddl_file=str(path),
        init_states_file=str(init_states_file or _default_init(path, init_states_path)),
        demo_file="",
    )


def _default_init(path, init_states_path):
    for folder in (Path("tasks/init"), path.parent.parent / "init", path.parent):
        candidate = init_states_path(path, folder)
        if candidate.exists():
            return candidate.resolve()
    return ""


def goal_predicates(task):
    goal = parse_bddl(task.bddl_file)["goal_state"]
    return [tuple(g) for g in goal]
