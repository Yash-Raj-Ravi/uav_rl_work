"""Common policy evaluation runner for RL agents and baseline policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from uav_battery_rl.algorithms.dqn import DQNAgent
from uav_battery_rl.algorithms.ppo import PPOAgent
from uav_battery_rl.algorithms.q_learning import TabularQLearningAgent
from uav_battery_rl.baselines.energy_efficient import EnergyEfficientBaseline
from uav_battery_rl.baselines.fixed_speed import FixedSpeedBaseline
from uav_battery_rl.environment.uav_env import UAVBatteryEnv
from uav_battery_rl.utils.config_loader import get_project_root, load_config


def load_policy(
    policy_type: str,
    model_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> Any:
    """Instantiate or load a policy with a unified ``predict(obs, deterministic=True)`` API."""
    cfg = config if config is not None else load_config()
    key = policy_type.lower().strip()

    if key == "fixed_speed":
        action = int(cfg.get("experiment", {}).get("fixed_speed_baseline_action", 2))
        return FixedSpeedBaseline(action=action, action_speeds=cfg["environment"]["action_speeds_mps"])
    if key == "energy_efficient":
        env = UAVBatteryEnv(config=cfg)
        return EnergyEfficientBaseline(power_model=env.power_model, action_speeds=env.action_speeds)
    if key == "q_learning":
        if model_path is None:
            raise ValueError("model_path is required to load a Q-learning policy.")
        return TabularQLearningAgent.load(model_path)
    if key == "dqn":
        if model_path is None:
            raise ValueError("model_path is required to load a DQN policy.")
        return DQNAgent.load(model_path)
    if key == "ppo":
        if model_path is None:
            raise ValueError("model_path is required to load a PPO policy.")
        return PPOAgent.load(model_path)

    raise ValueError(
        f"Unknown policy_type '{policy_type}'. Expected one of "
        "['q_learning', 'dqn', 'ppo', 'fixed_speed', 'energy_efficient']."
    )


def get_default_eval_seeds(config: dict[str, Any] | None = None) -> list[int]:
    """Return the configured evaluation seed range (default: 1000..1029)."""
    cfg = config if config is not None else load_config()
    exp = cfg.get("experiment", {})
    start = int(exp.get("evaluation_seeds_start", 1000))
    count = int(exp.get("evaluation_seeds_count", 30))
    return list(range(start, start + count))


def run_episode(
    env: UAVBatteryEnv,
    policy: Any,
    seed: int,
    deterministic: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Run a single evaluation episode and collect summary + step-by-step trajectory."""
    obs, info = env.reset(seed=int(seed))
    done = False
    total_reward = 0.0

    trajectory_rows: list[dict[str, Any]] = [
        {
            "step": 0,
            "time_s": 0.0,
            "x_m": float(info["position"][0]),
            "y_m": float(info["position"][1]),
            "action": -1,
            "speed_mps": 0.0,
            "power_w": 0.0,
            "energy_step_wh": 0.0,
            "total_energy_wh": 0.0,
            "soc": float(info["soc"]),
            "decision_soc": float(info["soc"]),
            "voltage_v": float(info["voltage"]),
            "current_a": float(info["current"]),
            "temp_c": float(info["temp"]),
            "stress": float(info["stress"]),
            "reward": 0.0,
            "waypoints_completed": int(info["waypoints_completed"]),
            "returning_home": bool(info["returning_home"]),
            "distance_to_target_m": float(info["distance_to_target_m"]),
            "decision_dist_target_m": float(info["distance_to_target_m"]),
            "distance_to_home_m": float(info["distance_to_home_m"]),
        }
    ]

    while not done:
        decision_soc = float(info["soc"])
        decision_dist_target_m = float(info["distance_to_target_m"])
        action, _ = policy.predict(obs, deterministic=deterministic)
        action_int = int(action)
        obs, reward, terminated, truncated, info = env.step(action_int)
        total_reward += float(reward)
        done = bool(terminated or truncated)

        trajectory_rows.append(
            {
                "step": int(info["step_count"]),
                "time_s": float(info["elapsed_time_s"]),
                "x_m": float(info["position"][0]),
                "y_m": float(info["position"][1]),
                "action": action_int,
                "speed_mps": float(info["speed_mps"]),
                "power_w": float(info["power_w"]),
                "energy_step_wh": float(info["energy_step_wh"]),
                "total_energy_wh": float(info["total_energy_wh"]),
                "soc": float(info["soc"]),
                "decision_soc": decision_soc,
                "voltage_v": float(info["voltage"]),
                "current_a": float(info["current"]),
                "temp_c": float(info["temp"]),
                "stress": float(info["stress"]),
                "reward": float(reward),
                "waypoints_completed": int(info["waypoints_completed"]),
                "returning_home": bool(info["returning_home"]),
                "distance_to_target_m": float(info["distance_to_target_m"]),
                "decision_dist_target_m": decision_dist_target_m,
                "distance_to_home_m": float(info["distance_to_home_m"]),
            }
        )

    summary = {
        "eval_seed": int(seed),
        "initial_soc": float(info.get("initial_soc", 1.0)),
        "layout_mode": str(info.get("layout_mode", "random")),
        "planned_distance_m": float(info.get("planned_distance_m", 0.0)),
        "scenario_feasible": bool(info.get("scenario_feasible", True)),
        "mission_success": bool(info["mission_success"]),
        "termination_reason": str(info["termination_reason"]),
        "waypoints_completed": int(info["waypoints_completed"]),
        "total_energy_wh": float(info["total_energy_wh"]),
        "flight_duration_s": float(info["elapsed_time_s"]),
        "num_steps": int(info["step_count"]),
        "final_soc": float(info["soc"]),
        "final_voltage_v": float(info["voltage"]),
        "max_temp_c": float(info["max_temp"]),
        "final_stress": float(info["stress"]),
        "episode_reward": float(total_reward),
    }
    mission_meta = {
        "home": info["home"].copy(),
        "waypoints": info["waypoints"].copy(),
    }
    return summary, pd.DataFrame(trajectory_rows), mission_meta


def evaluate_policy(
    policy: Any,
    algorithm_name: str,
    config: dict[str, Any] | None = None,
    seeds: list[int] | None = None,
    training_seed: int | None = None,
    output_dir: str | Path | None = None,
    save_csv: bool = True,
    save_sample_trajectory: bool = True,
) -> tuple[pd.DataFrame, dict[int, tuple[pd.DataFrame, dict[str, Any]]]]:
    """Evaluate a policy across identical evaluation seeds and save CSV outputs."""
    cfg = config if config is not None else load_config()
    eval_seeds = seeds if seeds is not None else get_default_eval_seeds(cfg)
    env = UAVBatteryEnv(config=cfg)

    rows: list[dict[str, Any]] = []
    trajectories: dict[int, tuple[pd.DataFrame, dict[str, Any]]] = {}

    for seed in eval_seeds:
        summary, traj_df, meta = run_episode(env=env, policy=policy, seed=seed, deterministic=True)
        summary["algorithm"] = algorithm_name
        summary["training_seed"] = training_seed
        rows.append(summary)
        trajectories[int(seed)] = (traj_df, meta)

    results_df = pd.DataFrame(rows)

    if save_csv:
        out_root = (
            Path(output_dir)
            if output_dir is not None
            else get_project_root() / cfg["experiment"]["output_dir"]
        )
        results_dir = out_root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{algorithm_name}_seed{training_seed}" if training_seed is not None else algorithm_name
        results_df.to_csv(results_dir / f"{tag}_eval.csv", index=False)

        if save_sample_trajectory and eval_seeds:
            traj_dir = out_root / "trajectories"
            traj_dir.mkdir(parents=True, exist_ok=True)
            first_seed = eval_seeds[0]
            trajectories[first_seed][0].to_csv(
                traj_dir / f"{tag}_evalseed{first_seed}_trajectory.csv",
                index=False,
            )

    return results_df, trajectories
