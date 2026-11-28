"""Training pipeline for Tabular Q-Learning."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from uav_battery_rl.algorithms.q_learning import TabularQLearningAgent
from uav_battery_rl.environment.uav_env import UAVBatteryEnv
from uav_battery_rl.utils.config_loader import get_project_root, load_config, save_yaml
from uav_battery_rl.utils.logger import setup_logger
from uav_battery_rl.utils.seed_manager import set_global_seed


def train_q_learning(
    seed: int = 0,
    smoke_test: bool = False,
    num_episodes: int | None = None,
    config_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train a Tabular Q-Learning agent on ``UAVBatteryEnv`` and save artifacts."""
    config = load_config(config_dir=config_dir, algorithm="q_learning")
    algo_cfg = config["algorithm"]
    episodes = (
        int(num_episodes)
        if num_episodes is not None
        else int(algo_cfg["smoke_num_episodes"] if smoke_test else algo_cfg["num_episodes"])
    )

    out_root = Path(output_dir) if output_dir is not None else get_project_root() / config["experiment"]["output_dir"]
    model_dir = out_root / "models" / "q_learning"
    log_dir = out_root / "logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"q_learning_seed{seed}.log"
    logger = setup_logger(f"train_q_learning_seed{seed}", log_file=log_file)
    set_global_seed(seed)

    env = UAVBatteryEnv(config=config)
    agent = TabularQLearningAgent(
        num_actions=int(env.action_space.n),
        config=algo_cfg,
        seed=seed,
    )

    log_interval = max(1, int(algo_cfg.get("log_interval_episodes", 100)))

    def _on_episode(ep: int, total: int, hist: dict[str, list[Any]]) -> None:
        if ep % log_interval == 0 or ep == total:
            recent_r = sum(hist["episode_reward"][-log_interval:]) / min(len(hist["episode_reward"]), log_interval)
            recent_s = sum(hist["mission_success"][-log_interval:]) / min(len(hist["mission_success"]), log_interval)
            logger.info(
                "Episode %d/%d | MeanReward(recent)=%.2f | SuccessRate=%.1f%% | Epsilon=%.3f",
                ep,
                total,
                recent_r,
                recent_s * 100.0,
                hist["epsilon"][-1],
            )

    logger.info("Starting Q-Learning training (seed=%d, episodes=%d, smoke_test=%s)", seed, episodes, smoke_test)
    history = agent.train(env=env, num_episodes=episodes, progress_callback=_on_episode)

    suffix = f"seed{seed}_smoke" if smoke_test else f"seed{seed}"
    model_path = agent.save(model_dir / f"q_learning_{suffix}.npz")
    train_log_path = log_dir / f"q_learning_{suffix}_train_log.csv"
    pd.DataFrame(history).to_csv(train_log_path, index=False)
    config_snapshot_path = save_yaml(config, log_dir / f"q_learning_{suffix}_config.yaml")

    logger.info("Saved Q-Learning model to %s", model_path)
    return {
        "algorithm": "q_learning",
        "seed": seed,
        "episodes": episodes,
        "model_path": model_path,
        "train_log_path": train_log_path,
        "config_path": config_snapshot_path,
        "mean_reward_last_10": float(sum(history["episode_reward"][-10:]) / max(1, len(history["episode_reward"][-10:]))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tabular Q-Learning UAV battery controller.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--smoke-test", action="store_true", help="Run short smoke test training.")
    parser.add_argument("--num-episodes", type=int, default=None, help="Override episode count.")
    parser.add_argument("--config-dir", type=str, default=None, help="Path to configs directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Path to outputs directory.")
    args = parser.parse_args()
    train_q_learning(
        seed=args.seed,
        smoke_test=args.smoke_test,
        num_episodes=args.num_episodes,
        config_dir=args.config_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
