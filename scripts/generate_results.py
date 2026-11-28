"""Generate publication-quality figures and animations from evaluation & training logs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from uav_battery_rl.evaluation.compare_algorithms import compare_all_policies, discover_trained_models
from uav_battery_rl.evaluation.evaluator import get_default_eval_seeds, load_policy, run_episode
from uav_battery_rl.environment.uav_env import UAVBatteryEnv
from uav_battery_rl.utils.config_loader import get_project_root, load_config
from uav_battery_rl.visualization.animate_uav import animate_uav_trajectory
from uav_battery_rl.visualization.battery_plots import (
    plot_battery_telemetry,
    plot_current_vs_time,
    plot_soc_vs_time,
    plot_temperature_vs_time,
    plot_voltage_vs_time,
)
from uav_battery_rl.visualization.training_curves import (
    plot_action_proportions_vs_soc,
    plot_algorithm_comparison,
    plot_paired_policy_comparison,
    plot_speed_vs_soc,
    plot_successful_mission_comparison,
    plot_training_curves,
)
from uav_battery_rl.visualization.trajectory import (
    plot_speed_vs_cumulative_distance,
    plot_trajectory,
    plot_trajectory_comparison,
)


def generate_all_visualizations(
    eval_seed: int | None = None,
    include_smoke: bool = False,
    num_eval_episodes: int | None = None,
) -> dict[str, Path]:
    """Generate comparison tables, training curves, battery plots, trajectories, and GIF."""
    config = load_config()
    out_root = get_project_root() / config["experiment"]["output_dir"]
    fig_dir = out_root / "figures"
    traj_dir = out_root / "trajectories"
    log_dir = out_root / "logs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    seeds = get_default_eval_seeds(config)
    if num_eval_episodes is not None:
        seeds = seeds[:num_eval_episodes]
    sample_seed = eval_seed if eval_seed is not None else seeds[0]

    _, summary_df = compare_all_policies(
        output_dir=out_root,
        seeds=seeds,
        include_smoke=include_smoke,
    )

    generated: dict[str, Path] = {}

    if not summary_df.empty:
        comp_path = fig_dir / "algorithm_comparison.png"
        fig = plot_algorithm_comparison(summary_df, save_path=comp_path)
        plt.close(fig)
        generated["algorithm_comparison"] = comp_path

    succ_csv = out_root / "results" / "successful_mission_summary.csv"
    if succ_csv.is_file():
        succ_df = pd.read_csv(succ_csv)
        if not succ_df.empty:
            succ_fig_path = fig_dir / "successful_mission_comparison.png"
            fig = plot_successful_mission_comparison(succ_df, save_path=succ_fig_path)
            plt.close(fig)
            generated["successful_mission_comparison"] = succ_fig_path

    paired_csv = out_root / "results" / "paired_policy_comparisons.csv"
    if paired_csv.is_file():
        paired_df = pd.read_csv(paired_csv)
        if not paired_df.empty:
            paired_fig_path = fig_dir / "paired_policy_comparison.png"
            fig = plot_paired_policy_comparison(paired_df, save_path=paired_fig_path)
            plt.close(fig)
            generated["paired_policy_comparison"] = paired_fig_path

    steps_csv = out_root / "results" / "all_steps_eval.csv"
    if steps_csv.is_file():
        steps_df = pd.read_csv(steps_csv)
        if not steps_df.empty:
            soc_speed_path = fig_dir / "speed_vs_soc_behavior.png"
            fig = plot_speed_vs_soc(steps_df, save_path=soc_speed_path)
            plt.close(fig)
            generated["speed_vs_soc_behavior"] = soc_speed_path

            soc_prop_path = fig_dir / "speed_proportions_vs_soc.png"
            fig = plot_action_proportions_vs_soc(steps_df, save_path=soc_prop_path)
            plt.close(fig)
            generated["speed_proportions_vs_soc"] = soc_prop_path

    # Training curves from available CSV logs
    train_logs: dict[str, pd.DataFrame] = {}
    for csv_path in sorted(log_dir.glob("*_train_log.csv")):
        if (not include_smoke) and ("smoke" in csv_path.stem):
            continue
        label = csv_path.stem.replace("_train_log", "")
        df = pd.read_csv(csv_path)
        if not df.empty:
            train_logs[label] = df

    if train_logs:
        curves_path = fig_dir / "training_curves.png"
        fig = plot_training_curves(train_logs, rolling_window=100, save_path=curves_path)
        plt.close(fig)
        generated["training_curves"] = curves_path

    # Trajectory & battery plots on sample_seed
    env = UAVBatteryEnv(config=config)
    arena_w = float(config["environment"]["arena_width_m"])
    arena_h = float(config["environment"]["arena_height_m"])

    policies_to_plot: dict[str, object] = {
        "Fixed Speed (15 m/s)": load_policy("fixed_speed", config=config),
        "Energy-Efficient (10 m/s)": load_policy("energy_efficient", config=config),
    }
    display_map = {
        "q_learning": "Tabular Q-Learning",
        "dqn": "DQN",
        "ppo": "PPO",
    }
    discovered = discover_trained_models(out_root / "models", include_smoke=include_smoke)
    for algo_name, ckpts in discovered.items():
        if ckpts:
            ckpt_seed, ckpt_path = ckpts[0]
            label = f"{display_map.get(algo_name, algo_name)} (seed {ckpt_seed})"
            policies_to_plot[label] = load_policy(algo_name, model_path=ckpt_path, config=config)

    traj_map: dict[str, pd.DataFrame] = {}
    mission_meta = None

    for label, policy in policies_to_plot.items():
        _, traj_df, meta = run_episode(env=env, policy=policy, seed=sample_seed, deterministic=True)
        traj_map[label] = traj_df
        mission_meta = meta
        safe_name = label.lower().split(" (")[0].replace(" ", "_").replace("-", "_")
        traj_csv = traj_dir / f"{safe_name}_seed{sample_seed}.csv"
        traj_df.to_csv(traj_csv, index=False)

    if mission_meta is not None:
        legacy_traj = fig_dir / f"trajectory_comparison_seed{sample_seed}.png"
        if legacy_traj.is_file():
            legacy_traj.unlink()

        route_path = fig_dir / f"common_mission_route_seed{sample_seed}.png"
        fig = plot_trajectory_comparison(
            traj_map,
            home=mission_meta["home"],
            waypoints=mission_meta["waypoints"],
            title=f"Common Predetermined Mission Route (Eval Seed {sample_seed})",
            arena_width_m=arena_w,
            arena_height_m=arena_h,
            save_path=route_path,
        )
        plt.close(fig)
        generated["common_mission_route"] = route_path

        spd_dist_path = fig_dir / f"speed_vs_distance_seed{sample_seed}.png"
        fig = plot_speed_vs_cumulative_distance(
            traj_map,
            title=f"Speed vs. Cumulative Mission Distance (Eval Seed {sample_seed})",
            save_path=spd_dist_path,
        )
        plt.close(fig)
        generated["speed_vs_distance"] = spd_dist_path

        # Detailed battery + trajectory plots for a representative policy
        rep_label = next(
            (k for k in traj_map if k.startswith("Tabular Q-Learning")),
            next((k for k in traj_map if k.startswith("PPO")), next(iter(traj_map))),
        )
        rep_key = rep_label.lower().split(" (")[0].replace(" ", "_").replace("-", "_")
        rep_df = traj_map[rep_label]

        for fname, fn in [
            (f"{rep_key}_trajectory_seed{sample_seed}.png", lambda p: plot_trajectory(rep_df, mission_meta["home"], mission_meta["waypoints"], title=f"Trajectory ({rep_label})", arena_width_m=arena_w, arena_height_m=arena_h, save_path=p)),
            (f"{rep_key}_battery_telemetry_seed{sample_seed}.png", lambda p: plot_battery_telemetry(rep_df, title=f"Battery Telemetry ({rep_label})", save_path=p)),
            (f"{rep_key}_soc_seed{sample_seed}.png", lambda p: plot_soc_vs_time(rep_df, save_path=p)),
            (f"{rep_key}_voltage_seed{sample_seed}.png", lambda p: plot_voltage_vs_time(rep_df, save_path=p)),
            (f"{rep_key}_current_seed{sample_seed}.png", lambda p: plot_current_vs_time(rep_df, save_path=p)),
            (f"{rep_key}_temperature_seed{sample_seed}.png", lambda p: plot_temperature_vs_time(rep_df, save_path=p)),
        ]:
            out_p = fig_dir / fname
            f = fn(out_p)
            plt.close(f)
            generated[fname] = out_p

        gif_path = fig_dir / f"{rep_key}_replay_seed{sample_seed}.gif"
        anim = animate_uav_trajectory(
            rep_df,
            home=mission_meta["home"],
            waypoints=mission_meta["waypoints"],
            save_path=gif_path,
            arena_width_m=arena_w,
            arena_height_m=arena_h,
            title=f"UAV Replay ({rep_label})",
        )
        plt.close(anim._fig)
        generated["replay_gif"] = gif_path

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation tables and visualization figures.")
    parser.add_argument("--eval-seed", type=int, default=None, help="Sample evaluation seed for trajectory/battery plots.")
    parser.add_argument("--num-episodes", type=int, default=None, help="Limit number of evaluation seeds.")
    parser.add_argument("--include-smoke", action="store_true", help="Include smoke-test checkpoints.")
    args = parser.parse_args()

    outputs = generate_all_visualizations(
        eval_seed=args.eval_seed,
        include_smoke=args.include_smoke,
        num_eval_episodes=args.num_episodes,
    )
    for k, path in outputs.items():
        print(f"Generated {k}: {path}")


if __name__ == "__main__":
    main()
