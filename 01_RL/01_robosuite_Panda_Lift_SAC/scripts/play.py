"""Watch a saved policy in the MuJoCo window, paced to simulation time."""

import argparse
from pathlib import Path

import torch
from stable_baselines3 import SAC

from common import config_for_model, configure_console, evaluate, make_eval_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=30042)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    configure_console()
    config = config_for_model(args.model, args.config)
    torch.set_num_threads(config["torch_threads"])
    model = SAC.load(args.model, device=config["device"])
    env = make_eval_env(config, render=True)
    try:
        summary, rows = evaluate(model, env, range(args.seed_start, args.seed_start + args.episodes), render=True)
        for row in rows:
            print(row)
        print(summary)
    except KeyboardInterrupt:
        print("Playback stopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
