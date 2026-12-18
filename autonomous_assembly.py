"""Run Sawyer's autonomous NutAssemblySquare simulation."""

import argparse
import logging

import numpy as np

from controllers.nut_assembly import run_episode
from environments.nut_assembly import create_environment


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, help="Seed the reset sequence")
    parser.add_argument("--horizon", type=int, default=1200, help="Step limit")
    parser.add_argument(
        "--random-pole",
        "--random-peg",
        action="store_true",
        help="Randomize both peg positions on each reset",
    )
    parser.add_argument("--render", action="store_true", help="Show MuJoCo")
    parser.add_argument("--verbose", action="store_true", help="Log stages")
    args = parser.parse_args()
    if args.episodes <= 0 or args.horizon <= 0:
        parser.error("--episodes and --horizon must be positive")
    return args


def main():
    args = parse_args()
    if args.verbose:
        logger = logging.getLogger("controllers")
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)

    env = create_environment(
        render=args.render,
        camera_obs=False,
        control_freq=25,
        horizon=args.horizon,
        seed=args.seed,
        autonomous=True,
        random_pole=args.random_pole,
    )
    successes = 0
    try:
        for episode in range(1, args.episodes + 1):
            result = run_episode(env)
            successes += result.success
            status = (
                "success" if result.success else f"failed in {result.state}"
            )
            error = result.alignment
            target = ""
            if args.random_pole:
                positions = env.sim.data.body_xpos
                x, y, _ = positions[env.peg1_body_id]
                rx, ry, _ = positions[env.peg2_body_id]
                target = (
                    f"peg_xy=({x:.4f}, {y:.4f}) m  "
                    f"round_peg_xy=({rx:.4f}, {ry:.4f}) m  "
                )
            print(
                f"Episode {episode}  {status}  {result.steps} steps  "
                f"{target}Robosuite={result.task_success}  "
                f"offset={1000 * error.lateral:.2f} mm  "
                f"yaw={np.degrees(error.yaw):.2f} deg  "
                f"home error={result.home_error:.4f} rad  "
                f"retries={result.grasp_retries + result.insertion_retries}",
                flush=True,
            )
            if result.reason:
                print(f"  {result.reason}", flush=True)
    finally:
        env.close()
    print(f"{successes}/{args.episodes} assemblies completed")
    return int(successes != args.episodes)


if __name__ == "__main__":
    raise SystemExit(main())
