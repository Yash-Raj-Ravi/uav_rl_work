"""Run training experiments for Q-Learning, DQN, and PPO across configured seeds."""

from __future__ import annotations

import argparse

from uav_battery_rl.training.train_dqn import train_dqn
from uav_battery_rl.training.train_ppo import train_ppo
from uav_battery_rl.training.train_q_learning import train_q_learning
from uav_battery_rl.utils.config_loader import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all RL training experiments.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override training seeds.")
    parser.add_argument("--smoke-test", action="store_true", help="Run short smoke test budgets.")
    args = parser.parse_args()

    config = load_config()
    seeds = args.seeds if args.seeds is not None else list(config["experiment"]["training_seeds"])

    for seed in seeds:
        print(f"\n--- Training Q-Learning (seed={seed}) ---")
        train_q_learning(seed=seed, smoke_test=args.smoke_test)

        print(f"\n--- Training DQN (seed={seed}) ---")
        train_dqn(seed=seed, smoke_test=args.smoke_test)

        print(f"\n--- Training PPO (seed={seed}) ---")
        train_ppo(seed=seed, smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
