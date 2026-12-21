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
    from libero_sim.policies import load_policy
    from libero_sim.runner import evaluate_task

    task = resolve_task(args)
    policy = load_policy(args.policy)
    print(f"{task.suite} #{task.task_id}: {task.language}")
    rate, _ = evaluate_task(
        task,
        policy,
        episodes=args.episodes,
        resolution=args.resolution,
        video_dir=args.video_dir,
        horizon=args.horizon,
        seed=args.seed,
    )
    print(f"Tỉ lệ thành công: {rate * 100:.1f}%")


def cmd_eval(args):
    from libero_sim.policies import load_policy
    from libero_sim.runner import evaluate_task
    from libero_sim.tasks import list_tasks

    policy = load_policy(args.policy)
    report = {}
    groups = [("custom", [resolve_task_file(b, args.init_states) for b in args.bddl])] if args.bddl else [(s, list_tasks(s)) for s in args.suite]
    for suite, tasks in groups:
        if args.task_ids and suite != "custom":
            tasks = [t for t in tasks if t.task_id in args.task_ids]
        rates = {}
        for task in tasks:
            print(f"\n{suite} #{task.task_id}: {task.language}")
            rate, _ = evaluate_task(
                task,
                policy,
                episodes=args.episodes,
                resolution=args.resolution,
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


def resolve_task_file(bddl, init_states=None):
    from libero_sim.custom import task_from_bddl

    return task_from_bddl(bddl, init_states)


def resolve_task(args):
    if getattr(args, "bddl", None):
        return resolve_task_file(args.bddl, getattr(args, "init_states", None))
    from libero_sim.tasks import get_task

    return get_task(args.suite, args.task_id)


def cmd_replay(args):
    from libero_sim.replay import replay_demo

    task = resolve_task(args)
    path = args.file or task.demo_file
    video = args.video or f"videos/replay_{task.name}_demo{args.demo}_{args.mode}.mp4"
    result = replay_demo(task, path, args.demo, args.mode, args.resolution, video)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_view(args):
    from libero_sim.policies import load_policy
    from libero_sim.tasks import get_task
    from libero_sim.viewer import view

    view(
        get_task(args.suite, args.task_id),
        load_policy(args.policy),
        args.episodes,
        resolution=args.resolution,
        scale=args.scale,
        realtime=not args.fast,
        horizon=args.horizon,
        seed=args.seed,
    )


def cmd_make_task(args):
    from libero_sim.taskgen import generate_bddl, load_spec

    path = generate_bddl(load_spec(args.spec), args.out_dir)
    print(path)
    print(path.read_text())


def cmd_show(args):
    import imageio.v2 as imageio

    from libero_sim.custom import goal_predicates
    from libero_sim.env import make_env, reset_env, tiled_frame

    task = resolve_task(args)
    env = make_env(task, resolution=args.resolution, seed=args.seed)
    try:
        obs = reset_env(env)
        print(f"Task: {task.language}")
        print(f"Mục tiêu: {goal_predicates(task) if task.suite == 'custom' else '(xem BDDL)'}")
        print(f"Đầu tay (eef): {obs['robot0_eef_pos'].round(3)}")
        for name in env.env.objects_dict:
            if f"{name}_pos" in obs:
                print(f"  {name:28s} {obs[f'{name}_pos'].round(3)}")
        Path(args.image).parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(args.image, tiled_frame(obs))
        print(f"Ảnh scene (agentview | wrist): {args.image}")
    finally:
        env.close()
    if args.viewer:
        from libero_sim.policies import ZeroPolicy
        from libero_sim.viewer import view

        view(task, ZeroPolicy(), episodes=1, resolution=args.resolution, seed=args.seed)


def cmd_teleop(args):
    from libero_sim.teleop import teleop

    teleop(
        resolve_task(args),
        args.out,
        num_demos=args.num_demos,
        resolution=args.resolution,
        scale=args.scale,
        pos_speed=args.pos_speed,
        rot_speed=args.rot_speed,
        seed=args.seed,
    )


def cmd_collect(args):
    from libero_sim.collect import collect_scripted
    from libero_sim.scripted import PickPlacePolicy

    policy = PickPlacePolicy(source=args.source, target=args.target, noise=args.noise, seed=args.seed)
    collect_scripted(
        resolve_task(args),
        policy,
        args.out,
        num_demos=args.num_demos,
        horizon=args.horizon,
        seed=args.seed,
    )


def cmd_build(args):
    from libero_sim.collect import build_dataset

    out = args.out or str(Path(args.raw).with_name(Path(args.raw).stem.replace("_raw", "") + "_demo.hdf5"))
    build_dataset(args.raw, out, resolution=args.resolution, only_success=not args.keep_failed)


def cmd_make_init(args):
    from libero_sim.initgen import generate_init_states, init_states_path, save_init_states

    task = resolve_task_file(args.bddl)
    print(f"Sinh {args.num} init state cho: {task.language}")
    states = generate_init_states(task, num=args.num, seed=args.seed, settle_steps=args.settle_steps)
    path = save_init_states(states, args.out or init_states_path(task.bddl_file, args.out_dir))
    print(f"Đã lưu {states.shape} vào {path}")


def add_task_args(p):
    p.add_argument("--bddl", default=None)
    p.add_argument("--suite", default="libero_spatial", choices=SUITES)
    p.add_argument("--task-id", type=int, default=0)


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
    add_task_args(p)
    p.add_argument("--init-states", default=None)
    p.add_argument("--policy", default="random")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--video-dir", default="videos")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_rollout)

    p = sub.add_parser("eval")
    p.add_argument("--suite", nargs="+", default=["libero_spatial"], choices=SUITES)
    p.add_argument("--bddl", nargs="+", default=None)
    p.add_argument("--init-states", default=None)
    p.add_argument("--task-ids", type=int, nargs="*")
    p.add_argument("--policy", default="random")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--resolution", type=int, default=128)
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
    add_task_args(p)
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
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--scale", type=float, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fast", action="store_true")
    p.set_defaults(func=cmd_view)

    p = sub.add_parser("make-task")
    p.add_argument("--spec", required=True)
    p.add_argument("--out-dir", default="tasks/bddl")
    p.set_defaults(func=cmd_make_task)

    p = sub.add_parser("make-init")
    p.add_argument("--bddl", required=True)
    p.add_argument("--num", type=int, default=50)
    p.add_argument("--out", default=None)
    p.add_argument("--out-dir", default="tasks/init")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--settle-steps", type=int, default=20)
    p.set_defaults(func=cmd_make_init)

    p = sub.add_parser("show")
    add_task_args(p)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--image", default="videos/scene.png")
    p.add_argument("--viewer", action="store_true")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("teleop")
    add_task_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--num-demos", type=int, default=50)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--pos-speed", type=float, default=0.6)
    p.add_argument("--rot-speed", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_teleop)

    p = sub.add_parser("collect")
    add_task_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--num-demos", type=int, default=50)
    p.add_argument("--source", default=None)
    p.add_argument("--target", default=None)
    p.add_argument("--noise", type=float, default=0.004)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("build")
    p.add_argument("--raw", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--keep-failed", action="store_true")
    p.set_defaults(func=cmd_build)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)
