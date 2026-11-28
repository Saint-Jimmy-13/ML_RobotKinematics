import argparse
import sys
import time

from envs.marrtino_arm import MARRtinoArmEnv
from envs.reacher3_v6 import Reacher3Env
from envs.reacher_v6 import ReacherEnv


def print_header(njoints: int, ndim: int) -> None:
    cols = [f"j{i}" for i in range(njoints)]
    cols += [f"cos(j{i})" for i in range(njoints)]
    cols += [f"sin(j{i})" for i in range(njoints)]
    if ndim == 2:
        cols += ["ft_x", "ft_y", "ft_qw", "ft_qz"]
    elif ndim == 3:
        cols += ["ft_x", "ft_y", "ft_z", "ft_qw", "ft_qx", "ft_qy", "ft_qz"]
    print(";".join(cols))


def print_obs(obs, njoints: int, ndim: int) -> None:
    values = list(obs[: 3 * njoints])
    if ndim == 2:
        values += list(obs[-6:-2])
    elif ndim == 3:
        values += list(obs[-10:-3])
    print("; ".join(f"{v:6.3f}" for v in values))


def dorun(args: argparse.Namespace) -> None:
    render_mode = "human" if args.render else None
    env_map = {
        "r2": ReacherEnv,
        "r3": Reacher3Env,
        "r5": MARRtinoArmEnv,
    }
    env_cls = env_map.get(args.env)
    if env_cls is None:
        print(f"Unknown environment {args.env}")
        sys.exit(1)

    env = env_cls(render_mode=render_mode)
    if args.log:
        print_header(env.njoints, env.ndim)

    observation, _ = env.reset(seed=args.seed)
    env.action_space.seed(seed=args.seed)
    if args.log:
        print_obs(observation, env.njoints, env.ndim)

    for _ in range(1, args.steps):
        action = env.action_space.sample()
        observation, _, terminated, truncated, _ = env.step(action)
        if args.log:
            print_obs(observation, env.njoints, env.ndim)
        if render_mode == "human":
            time.sleep(0.1)
        if terminated or truncated:
            observation, _ = env.reset()

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MuJoCo robot arm simulation.")
    parser.add_argument("-env", type=str, default="r2", help="environment [r2, r3, r5] (default: r2)")
    parser.add_argument("-steps", type=int, default=10000, help="Execution steps (default: 10000)")
    parser.add_argument("-seed", type=int, default=1000, help="Random seed (default: 1000)")
    parser.add_argument("--render", default=False, action="store_true", help="Enable rendering")
    parser.add_argument("--log", default=False, action="store_true", help="Enable CSV data log")
    dorun(parser.parse_args())
