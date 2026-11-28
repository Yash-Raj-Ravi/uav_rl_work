"""Cross-algorithm evaluation and quantitative comparison."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Any

import pandas as pd

from uav_battery_rl.evaluation.evaluator import evaluate_policy, get_default_eval_seeds, load_policy
from uav_battery_rl.evaluation.metrics import (
    compute_paired_comparisons,
    summarize_behavior_by_algorithm,
    summarize_by_algorithm,
    summarize_by_training_seed,
    summarize_successful_missions,
)
from uav_battery_rl.utils.config_loader import get_project_root, load_config
from uav_battery_rl.utils.logger import setup_logger


def _extract_seed_from_filename(path: Path) -> int | None:
    match = re.search(r"seed(\d+)", path.stem)
    return int(match.group(1)) if match else None


def discover_trained_models(
    models_dir: str | Path,
    include_smoke: bool = False,
) -> dict[str, list[tuple[int | None, Path]]]:
    """Discover saved model checkpoints for ``q_learning``, ``dqn``, and ``ppo``."""
    base = Path(models_dir)
    patterns = {
        "q_learning": ("q_learning", "*.npz"),
        "dqn": ("dqn", "*.zip"),
        "ppo": ("ppo", "*.zip"),
    }
    discovered: dict[str, list[tuple[int | None, Path]]] = {}
    for algo, (subdir, glob_pat) in patterns.items():
        folder = base / subdir
        if not folder.is_dir():
            discovered[algo] = []
            continue
        files = sorted(folder.glob(glob_pat))
        if not include_smoke:
            files = [p for p in files if "smoke" not in p.stem]
        discovered[algo] = [(_extract_seed_from_filename(p), p) for p in files]
    return discovered


def compare_all_policies(
    config_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    seeds: list[int] | None = None,
    include_smoke: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all baselines and discovered RL checkpoints on identical scenarios."""
    config = load_config(config_dir=config_dir)
    out_root = (
        Path(output_dir)
        if output_dir is not None
        else get_project_root() / config["experiment"]["output_dir"]
    )
    results_dir = out_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("compare_algorithms", log_file=out_root / "logs" / "evaluation.log")

    eval_seeds = seeds if seeds is not None else get_default_eval_seeds(config)
    all_frames: list[pd.DataFrame] = []
    all_step_frames: list[pd.DataFrame] = []

    def _collect_steps(algo_name: str, train_seed: int | None, trajs: dict[int, tuple[pd.DataFrame, dict[str, Any]]]) -> None:
        for ev_seed, (tdf, _) in trajs.items():
            sub = tdf.copy()
            sub["algorithm"] = algo_name
            sub["training_seed"] = train_seed
            sub["eval_seed"] = ev_seed
            all_step_frames.append(sub)

    for baseline_name in ("fixed_speed", "energy_efficient"):
        policy = load_policy(baseline_name, config=config)
        df, trajs = evaluate_policy(
            policy=policy,
            algorithm_name=baseline_name,
            config=config,
            seeds=eval_seeds,
            training_seed=None,
            output_dir=out_root,
        )
        all_frames.append(df)
        _collect_steps(baseline_name, None, trajs)
        logger.info("Evaluated baseline '%s' on %d seeds.", baseline_name, len(eval_seeds))

    discovered = discover_trained_models(out_root / "models", include_smoke=include_smoke)
    for algo_name, checkpoints in discovered.items():
        if not checkpoints:
            logger.warning("No saved models found for '%s' under %s.", algo_name, out_root / "models" / algo_name)
            continue
        for train_seed, model_path in checkpoints:
            policy = load_policy(algo_name, model_path=model_path, config=config)
            df, trajs = evaluate_policy(
                policy=policy,
                algorithm_name=algo_name,
                config=config,
                seeds=eval_seeds,
                training_seed=train_seed,
                output_dir=out_root,
            )
            all_frames.append(df)
            _collect_steps(algo_name, train_seed, trajs)
            logger.info("Evaluated '%s' (model=%s) on %d seeds.", algo_name, model_path.name, len(eval_seeds))

    all_episodes_df = pd.concat(all_frames, ignore_index=True)
    all_steps_df = pd.concat(all_step_frames, ignore_index=True) if all_step_frames else pd.DataFrame()
    summary_df = summarize_by_algorithm(all_episodes_df)
    successful_df = summarize_successful_missions(all_episodes_df)
    paired_df = compute_paired_comparisons(all_episodes_df)
    seed_summary_df = summarize_by_training_seed(all_episodes_df)
    behavior_df = summarize_behavior_by_algorithm(all_steps_df, all_episodes_df)

    all_episodes_df.to_csv(results_dir / "all_episodes_eval.csv", index=False)
    summary_df.to_csv(results_dir / "algorithm_comparison.csv", index=False)
    if not successful_df.empty:
        successful_df.to_csv(results_dir / "successful_mission_summary.csv", index=False)
    if not paired_df.empty:
        paired_df.to_csv(results_dir / "paired_policy_comparisons.csv", index=False)
    if not seed_summary_df.empty:
        seed_summary_df.to_csv(results_dir / "training_seed_summary.csv", index=False)
    if not behavior_df.empty:
        behavior_df.to_csv(results_dir / "behavior_analysis.csv", index=False)
    if not all_steps_df.empty:
        all_steps_df.to_csv(results_dir / "all_steps_eval.csv", index=False)

    if "scenario_feasible" in all_episodes_df.columns:
        first_algo = all_episodes_df["algorithm"].iloc[0]
        first_df = all_episodes_df[all_episodes_df["algorithm"] == first_algo]
        infeasible_df = first_df[~first_df["scenario_feasible"].astype(bool)][
            ["eval_seed", "initial_soc", "layout_mode", "planned_distance_m", "scenario_feasible"]
        ].copy()
        infeasible_df.to_csv(results_dir / "infeasible_scenarios.csv", index=False)
        if not infeasible_df.empty:
            logger.warning(
                "Physically infeasible scenarios detected (preserved, not removed): seeds=%s",
                infeasible_df["eval_seed"].tolist(),
            )

    logger.info("Saved comparison table to %s", results_dir / "algorithm_comparison.csv")
    return all_episodes_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare UAV battery RL policies.")
    parser.add_argument("--config-dir", type=str, default=None, help="Path to configs directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Path to outputs directory.")
    parser.add_argument("--num-episodes", type=int, default=None, help="Override number of eval seeds.")
    parser.add_argument("--include-smoke", action="store_true", help="Include smoke-test checkpoints.")
    args = parser.parse_args()

    cfg = load_config(config_dir=args.config_dir)
    seeds = get_default_eval_seeds(cfg)
    if args.num_episodes is not None:
        seeds = seeds[: args.num_episodes]

    _, summary_df = compare_all_policies(
        config_dir=args.config_dir,
        output_dir=args.output_dir,
        seeds=seeds,
        include_smoke=args.include_smoke,
    )
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
