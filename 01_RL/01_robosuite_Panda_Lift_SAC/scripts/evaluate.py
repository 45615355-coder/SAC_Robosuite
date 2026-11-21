"""Independent evaluation on a specified seed range; no parameter updates."""

import argparse
from pathlib import Path

import torch
from stable_baselines3 import SAC

from common import PROJECT_ROOT, append_csv, config_for_model, configure_console, evaluate, make_eval_env, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="By default load the model run's saved configuration")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=20042, help="Different from the checkpoint-selection seeds")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    configure_console()
    config = config_for_model(args.model, args.config)
    torch.set_num_threads(config["torch_threads"])
    model = SAC.load(args.model, device=config["device"])
    env = make_eval_env(config)
    try:
        summary, rows = evaluate(model, env, range(args.seed_start, args.seed_start + args.episodes))
    finally:
        env.close()
    # A new directory preserves previous evaluations, including repeated seed ranges.
    from datetime import datetime
    output = PROJECT_ROOT / "results" / args.model.resolve().parent.name / ("eval_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    for row in rows:
        append_csv(output / "episodes.csv", row)
    write_json(output / "summary.json", {
        "model": str(args.model.resolve()), "seed_start": args.seed_start,
        "deterministic_actions": True, "environment": config["env"], **summary,
    })
    print(summary)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
