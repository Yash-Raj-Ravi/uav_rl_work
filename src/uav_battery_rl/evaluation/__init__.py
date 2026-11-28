"""Evaluation, metrics computation, and algorithm comparison utilities."""

from uav_battery_rl.evaluation.compare_algorithms import compare_all_policies, discover_trained_models
from uav_battery_rl.evaluation.evaluator import (
    evaluate_policy,
    get_default_eval_seeds,
    load_policy,
    run_episode,
)
from uav_battery_rl.evaluation.metrics import (
    action_distribution,
    aggregate_policy_metrics,
    compute_behavior_metrics,
    compute_paired_comparisons,
    holm_bonferroni,
    summarize_behavior_by_algorithm,
    summarize_by_algorithm,
    summarize_by_training_seed,
    summarize_successful_missions,
)

__all__ = [
    "action_distribution",
    "aggregate_policy_metrics",
    "compare_all_policies",
    "compute_behavior_metrics",
    "compute_paired_comparisons",
    "discover_trained_models",
    "evaluate_policy",
    "get_default_eval_seeds",
    "holm_bonferroni",
    "load_policy",
    "run_episode",
    "summarize_behavior_by_algorithm",
    "summarize_by_algorithm",
    "summarize_by_training_seed",
    "summarize_successful_missions",
]
