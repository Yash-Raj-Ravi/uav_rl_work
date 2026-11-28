"""Training pipeline for Deep Q-Network (DQN)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from uav_battery_rl.algorithms.dqn import DQNAgent
from uav_battery_rl.environment.uav_env import UAVBatteryEnv
from uav_battery_rl.training import EpisodeMetricsCallback
from uav_battery_rl.utils.config_loader import get_project_root, load_config, save_yaml
from uav_battery_rl.utils.logger import setup_logger
from uav_battery_rl.utils.seed_manager import set_global_seed


def train_dqn(
    seed: int = 0,
    smoke_test: bool = False,
    total_timesteps: int | None = None,
    config_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train a Stable-Baselines3 DQN agent on ``UAVBatteryEnv`` and save artifacts."""
    config = load_config(config_dir=config_dir, algorithm="dqn")
    algo_cfg = config["algorithm"]
    timesteps = (
        int(total_timesteps)
        if total_timesteps is not None
        else int(algo_cfg["smoke_total_timesteps"] if smoke_test else algo_cfg["total_timesteps"])
    )

    out_root = Path(output_dir) if output_dir is not None else get_project_root() / config["experiment"]["output_dir"]
    model_dir = out_root / "models" / "dqn"
    log_dir = out_root / "logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"dqn_seed{seed}.log"
    logger = setup_logger(f"train_dqn_seed{seed}", log_file=log_file)
    set_global_seed(seed)

    env = UAVBatteryEnv(config=config)
    env.reset(seed=seed)

    agent = DQNAgent(env=env, config=algo_cfg, seed=seed)
    callback = EpisodeMetricsCallback()

    logger.info("Starting DQN training (seed=%d, timesteps=%d, smoke_test=%s)", seed, timesteps, smoke_test)
    agent.train(total_timesteps=timesteps, callback=callback)

    suffix = f"seed{seed}_smoke" if smoke_test else f"seed{seed}"
    model_path = agent.save(model_dir / f"dqn_{suffix}.zip")
    train_log_path = log_dir / f"dqn_{suffix}_train_log.csv"
    pd.DataFrame(callback.history).to_csv(train_log_path, index=False)
    config_snapshot_path = save_yaml(config, log_dir / f"dqn_{suffix}_config.yaml")

    rewards = callback.history["episode_reward"]
    mean_r = float(sum(rewards[-10:]) / max(1, len(rewards[-10:]))) if rewards else 0.0
    logger.info("Saved DQN model to %s (episodes=%d, mean_reward_last_10=%.2f)", model_path, len(rewards), mean_r)

    return {
        "algorithm": "dqn",
        "seed": seed,
        "timesteps": timesteps,
        "episodes_completed": len(rewards),
        "model_path": model_path,
        "train_log_path": train_log_path,
        "config_path": config_snapshot_path,
        "mean_reward_last_10": mean_r,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DQN UAV battery controller.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--smoke-test", action="store_true", help="Run short smoke test training.")
    parser.add_argument("--total-timesteps", type=int, default=None, help="Override total timesteps.")
    parser.add_argument("--config-dir", type=str, default=None, help="Path to configs directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Path to outputs directory.")
    args = parser.parse_args()
    train_dqn(
        seed=args.seed,
        smoke_test=args.smoke_test,
        total_timesteps=args.total_timesteps,
        config_dir=args.config_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
