import argparse
import os


def cmd_tasks(args):
    from minilibero.tasks import TASKS

    for name, task in TASKS.items():
        objects = ", ".join(o.name for o in task.objects)
        print(f"{name:24s} \"{task.language}\"  [{objects}]  goal={task.goal}")


def cmd_show(args):
    import imageio
    import numpy as np

    from minilibero.env import MiniLiberoEnv

    env = MiniLiberoEnv(args.task, image_size=args.size, cameras=("agentview", "eye_in_hand", "sideview"))
    obs = env.reset(seed=args.seed)
    pos, _ = env.ee_pose()
    print(f"Task: {env.language}")
    print(f"Dau tay: {pos.round(3)}")
    for o in env.task.objects:
        p, _ = env.object_pose(o.name)
        print(f"  {o.name}: {p.round(3)}")
    if args.xml:
        with open(args.xml, "w") as f:
            f.write(env.xml)
        print(f"MJCF: {args.xml}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    imageio.imwrite(args.out, np.concatenate([obs[f"{c}_rgb"] for c in env.cameras], axis=1))
    print(f"Anh: {args.out}")


def cmd_view(args):
    import cv2
    import numpy as np

    from minilibero.env import MiniLiberoEnv

    env = MiniLiberoEnv(args.task, image_size=args.size, cameras=("agentview", "eye_in_hand", "sideview"))
    obs = env.reset(seed=args.seed)
    seed = args.seed
    idle = np.array([0, 0, 0, 0, 0, 0, -1.0])
    print("N: canh moi   ESC: thoat")
    while True:
        image = np.concatenate([obs[f"{c}_rgb"] for c in env.cameras], axis=1)
        cv2.imshow("MiniLibero", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(50)
        if key == 27:
            break
        if key in (ord("n"), ord("N")):
            seed += 1
            obs = env.reset(seed=seed)
        else:
            obs, _, _, _ = env.step(idle)
    cv2.destroyAllWindows()
    env.close()


def cmd_collect(args):
    from minilibero.collect import collect_scripted

    collect_scripted(args.task, args.out, args.num_demos, args.size, args.noise, args.seed, video=args.video)


def cmd_teleop(args):
    from minilibero.teleop import teleop

    teleop(args.task, args.out, args.num_demos, args.size, args.view_size, args.seed)


def cmd_replay(args):
    from minilibero.replay import replay

    replay(args.file, args.demo, args.mode, args.video)


def cmd_inspect(args):
    from minilibero.replay import inspect

    inspect(args.file)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="minilibero", description="Mo phong kieu LIBERO tu xay bang MuJoCo")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("tasks")
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("show")
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--out", default="videos/minilibero_scene.png")
    p.add_argument("--xml")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("view")
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=320)
    p.set_defaults(func=cmd_view)

    p = sub.add_parser("collect")
    p.add_argument("--task", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-demos", type=int, default=50)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--noise", type=float, default=0.006)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("teleop")
    p.add_argument("--task", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-demos", type=int, default=50)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--view-size", type=int, default=320)
    p.add_argument("--seed", type=int, default=1000)
    p.set_defaults(func=cmd_teleop)

    p = sub.add_parser("replay")
    p.add_argument("--file", required=True)
    p.add_argument("--demo", type=int, default=0)
    p.add_argument("--mode", choices=["actions", "states"], default="actions")
    p.add_argument("--video")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("inspect")
    p.add_argument("--file", required=True)
    p.set_defaults(func=cmd_inspect)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
