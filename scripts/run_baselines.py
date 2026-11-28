"""Run rule-based baseline evaluations (FixedSpeed and EnergyEfficient) across eval seeds."""

from __future__ import annotations

import argparse

from uav_battery_rl.evaluation.evaluator import evaluate_policy, get_default_eval_seeds, load_policy
from uav_battery_rl.evaluation.metrics import aggregate_policy_metrics
from uav_battery_rl.utils.config_loader import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate rule-based UAV baselines.")
    parser.add_argument("--num-episodes", type=int, default=None, help="Limit number of evaluation seeds.")
    args = parser.parse_args()

    config = load_config()
    seeds = get_default_eval_seeds(config)
    if args.num_episodes is not None:
        seeds = seeds[: args.num_episodes]

    for name in ("fixed_speed", "energy_efficient"):
        policy = load_policy(name, config=config)
        df, _ = evaluate_policy(policy=policy, algorithm_name=name, config=config, seeds=seeds)
        metrics = aggregate_policy_metrics(df)
        print(f"=== {name} ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
