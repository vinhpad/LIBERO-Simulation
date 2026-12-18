import argparse
import json
from pathlib import Path

from libero_sim.tasks import SUITES


def cmd_setup(args):
    from libero_sim.paths import ensure_libero_config

    path = ensure_libero_config(args.dataset_dir, overwrite=True)
    print(f"Đã ghi cấu hình LIBERO: {path}")
    print(path.read_text())


def cmd_tasks(args):
    from libero_sim.tasks import list_tasks

    for suite in args.suite or SUITES:
        tasks = list_tasks(suite)
        print(f"\n== {suite} ({len(tasks)} task)")
        for t in tasks:
            print(f"  [{t.task_id:2d}] {t.language}")


def cmd_rollout(args):
    from libero_sim.policies import load_policy, parse_policy_args
    from libero_sim.runner import evaluate_task
    from libero_sim.tasks import get_task

    task = get_task(args.suite, args.task_id)
    policy = load_policy(args.policy, **parse_policy_args(args.policy_arg))
    resolution = args.resolution or getattr(policy, "resolution", None) or 256
    print(f"{task.suite} #{task.task_id}: {task.language}")
    rate, _ = evaluate_task(
        task,
        policy,
        episodes=args.episodes,
        resolution=resolution,
        video_dir=args.video_dir,
        horizon=args.horizon,
        seed=args.seed,
    )
    print(f"Tỉ lệ thành công: {rate * 100:.1f}%")


def cmd_eval(args):
    from libero_sim.policies import load_policy, parse_policy_args
    from libero_sim.runner import evaluate_task
    from libero_sim.tasks import list_tasks

    policy = load_policy(args.policy, **parse_policy_args(args.policy_arg))
    resolution = args.resolution or getattr(policy, "resolution", None) or 128
    report = {}
    for suite in args.suite:
        tasks = list_tasks(suite)
        if args.task_ids:
            tasks = [t for t in tasks if t.task_id in args.task_ids]
        rates = {}
        for task in tasks:
            print(f"\n{suite} #{task.task_id}: {task.language}")
            rate, _ = evaluate_task(
                task,
                policy,
                episodes=args.episodes,
                resolution=resolution,
                video_dir=args.video_dir,
                seed=args.seed,
            )
            rates[task.language] = rate
            print(f"  -> {rate * 100:.1f}%")
        mean = sum(rates.values()) / max(len(rates), 1)
        report[suite] = {"mean": mean, "tasks": rates}
        print(f"\n{suite}: trung bình {mean * 100:.1f}%")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"Đã lưu kết quả: {args.output}")


def cmd_download(args):
    from libero_sim.dataset import download
    from libero_sim.tasks import list_tasks

    names = None
    if args.task_ids is not None:
        tasks = list_tasks(args.suite)
        names = [tasks[i].name for i in args.task_ids]
    for path in download(args.suite, names, args.target):
        print(path)


def cmd_inspect(args):
    from libero_sim.dataset import DemoFile
    from libero_sim.tasks import get_task

    path = args.file or get_task(args.suite, args.task_id).demo_file
    with DemoFile(path) as demos:
        print(json.dumps(demos.summary(), indent=2, ensure_ascii=False))
        demo = demos.demo(args.demo)
        for key, value in demo.items():
            print(f"  {key:16s} {value.shape} {value.dtype}")


def cmd_replay(args):
    from libero_sim.replay import replay_demo
    from libero_sim.tasks import get_task

    task = get_task(args.suite, args.task_id)
    path = args.file or task.demo_file
    video = args.video or f"videos/replay_{task.suite}_task{task.task_id:02d}_demo{args.demo}_{args.mode}.mp4"
    result = replay_demo(task, path, args.demo, args.mode, args.resolution, video)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_view(args):
    from libero_sim.policies import load_policy, parse_policy_args
    from libero_sim.tasks import get_task
    from libero_sim.viewer import view

    view(get_task(args.suite, args.task_id), load_policy(args.policy, **parse_policy_args(args.policy_arg)), args.episodes)


def build_parser():
    parser = argparse.ArgumentParser(prog="libero_sim")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup")
    p.add_argument("--dataset-dir", default=None)
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser("tasks")
    p.add_argument("--suite", nargs="*", choices=SUITES)
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("rollout")
    p.add_argument("--suite", default="libero_spatial", choices=SUITES)
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--policy", default="random")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--policy-arg", action="append", metavar="KEY=VALUE")
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--video-dir", default="videos")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_rollout)

    p = sub.add_parser("eval")
    p.add_argument("--suite", nargs="+", default=["libero_spatial"], choices=SUITES)
    p.add_argument("--task-ids", type=int, nargs="*")
    p.add_argument("--policy", default="random")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--policy-arg", action="append", metavar="KEY=VALUE")
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--video-dir", default=None)
    p.add_argument("--output", default="results/eval.json")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("download")
    p.add_argument("--suite", default="libero_spatial", choices=SUITES)
    p.add_argument("--task-ids", type=int, nargs="*")
    p.add_argument("--target", default=None)
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("inspect")
    p.add_argument("--suite", default="libero_spatial", choices=SUITES)
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--file", default=None)
    p.add_argument("--demo", type=int, default=0)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("replay")
    p.add_argument("--suite", default="libero_spatial", choices=SUITES)
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--file", default=None)
    p.add_argument("--demo", type=int, default=0)
    p.add_argument("--mode", choices=["actions", "states"], default="actions")
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--video", default=None)
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("view")
    p.add_argument("--suite", default="libero_spatial", choices=SUITES)
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--policy", default="random")
    p.add_argument("--policy-arg", action="append", metavar="KEY=VALUE")
    p.add_argument("--episodes", type=int, default=1)
    p.set_defaults(func=cmd_view)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)
