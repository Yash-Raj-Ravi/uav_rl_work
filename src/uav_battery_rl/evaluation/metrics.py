"""Performance, energy, endurance, statistical aggregation, and policy behavior metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _ci95_halfwidth(sample_std: float, n: int) -> float:
    """Compute exact Student-t 95% confidence interval half-width, or NaN if n <= 1."""
    if n <= 1 or not math.isfinite(sample_std):
        return float("nan")
    try:
        from scipy.stats import t as student_t

        t_crit = float(student_t.ppf(0.975, df=n - 1))
    except ImportError:
        t_crit = 1.96
    return float(t_crit * sample_std / math.sqrt(n))


def holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down family-wise error correction to p-values."""
    arr = np.asarray(p_values, dtype=float)
    adjusted = np.full(arr.shape, np.nan, dtype=float)
    valid_idx = np.where(np.isfinite(arr))[0]
    m = len(valid_idx)
    if m == 0:
        return adjusted

    order = valid_idx[np.argsort(arr[valid_idx])]
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, (m - rank) * float(arr[idx]))
        running_max = max(running_max, scaled)
        adjusted[idx] = running_max
    return adjusted


def aggregate_policy_metrics(episodes_df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics over a single policy/seed evaluation DataFrame."""
    if episodes_df.empty:
        raise ValueError("Cannot aggregate metrics from an empty episodes DataFrame.")

    success_series = episodes_df["mission_success"].astype(bool)
    n_episodes = int(len(episodes_df))
    n_success = int(success_series.sum())
    n_failed = n_episodes - n_success

    has_feas = "scenario_feasible" in episodes_df.columns
    if has_feas:
        feas_mask = episodes_df["scenario_feasible"].astype(bool)
        feas_df = episodes_df[feas_mask]
        infeas_df = episodes_df[~feas_mask]
        infeasible_failures = int((~infeas_df["mission_success"].astype(bool)).sum())
        algorithm_failures = int((~feas_df["mission_success"].astype(bool)).sum())
        feas_rate = float(feas_df["mission_success"].astype(bool).mean()) if len(feas_df) > 0 else float("nan")
    else:
        infeasible_failures = 0
        algorithm_failures = n_failed
        feas_rate = float(n_success / n_episodes)

    ddof = 1 if n_episodes > 1 else 0
    return {
        "num_episodes": n_episodes,
        "mission_completion_rate": float(n_success / n_episodes),
        "feasible_completion_rate": feas_rate,
        "failed_mission_count": int(n_failed),
        "infeasible_failures": infeasible_failures,
        "algorithm_failures": algorithm_failures,
        "total_energy_mean_wh": float(episodes_df["total_energy_wh"].mean()),
        "total_energy_std_wh": float(episodes_df["total_energy_wh"].std(ddof=ddof)),
        "flight_duration_mean_s": float(episodes_df["flight_duration_s"].mean()),
        "flight_duration_std_s": float(episodes_df["flight_duration_s"].std(ddof=ddof)),
        "final_soc_mean": float(episodes_df["final_soc"].mean()),
        "final_soc_std": float(episodes_df["final_soc"].std(ddof=ddof)),
        "episode_reward_mean": float(episodes_df["episode_reward"].mean()),
        "episode_reward_std": float(episodes_df["episode_reward"].std(ddof=ddof)),
        "max_temp_mean_c": float(episodes_df["max_temp_c"].mean()),
        "max_temp_peak_c": float(episodes_df["max_temp_c"].max()),
        "final_stress_mean": float(episodes_df["final_stress"].mean()),
    }


def summarize_by_training_seed(all_episodes_df: pd.DataFrame) -> pd.DataFrame:
    """Produce per-(algorithm, training_seed) summary across all evaluation scenarios."""
    if all_episodes_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for algo_name, algo_df in all_episodes_df.groupby("algorithm", sort=False):
        if "training_seed" in algo_df.columns and algo_df["training_seed"].notna().any():
            for train_seed, seed_df in algo_df.groupby("training_seed", dropna=False):
                agg = aggregate_policy_metrics(seed_df)
                rows.append({"algorithm": algo_name, "training_seed": int(train_seed), **agg})
        else:
            agg = aggregate_policy_metrics(algo_df)
            rows.append({"algorithm": algo_name, "training_seed": None, **agg})
    return pd.DataFrame(rows)


def summarize_successful_missions(all_episodes_df: pd.DataFrame) -> pd.DataFrame:
    """Compute energy, duration, final SoC, and max temp over successful feasible missions only.

    For RL policies with multiple training seeds, successful physically-feasible runs are
    first averaged per evaluation scenario (``eval_seed``) so that each unique scenario
    contributes one paired observation when computing scenario-level mean, SD, and 95% CI.
    """
    if all_episodes_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for algo_name, algo_df in all_episodes_df.groupby("algorithm", sort=False):
        work_df = algo_df.copy()
        work_df["mission_success"] = work_df["mission_success"].astype(bool)
        has_feas = "scenario_feasible" in work_df.columns
        if has_feas:
            work_df["scenario_feasible"] = work_df["scenario_feasible"].astype(bool)
            feas_mask = work_df["scenario_feasible"]
        else:
            feas_mask = pd.Series(True, index=work_df.index)

        has_seeds = "training_seed" in work_df.columns and work_df["training_seed"].notna().any()
        num_seeds = int(work_df["training_seed"].nunique(dropna=True)) if has_seeds else 1

        total_scens = int(work_df["eval_seed"].nunique())
        feas_scens = int(work_df.loc[feas_mask, "eval_seed"].nunique())
        infeas_scens = total_scens - feas_scens
        feasible_runs_total = int(feas_mask.sum())

        infeasible_failures = int((~work_df.loc[~feas_mask, "mission_success"]).sum())
        algorithm_failures = int((~work_df.loc[feas_mask, "mission_success"]).sum())

        succ_df = work_df[feas_mask & work_df["mission_success"]]
        succ_count = int(len(succ_df))

        if succ_count == 0:
            rows.append(
                {
                    "algorithm": algo_name,
                    "num_training_seeds": num_seeds,
                    "total_eval_scenarios": total_scens,
                    "feasible_scenarios": feas_scens,
                    "infeasible_scenarios": infeas_scens,
                    "feasible_runs_total": feasible_runs_total,
                    "successful_mission_count": 0,
                    "successful_unique_scenarios": 0,
                    "algorithm_failures": algorithm_failures,
                    "infeasible_failures": infeasible_failures,
                    "successful_mission_energy_mean_wh": float("nan"),
                    "successful_mission_energy_std_wh": float("nan"),
                    "successful_mission_energy_ci95_wh": float("nan"),
                    "successful_mission_energy_seed_std_wh": float("nan"),
                    "successful_mission_duration_mean_s": float("nan"),
                    "successful_mission_duration_std_s": float("nan"),
                    "successful_mission_duration_ci95_s": float("nan"),
                    "successful_mission_duration_seed_std_s": float("nan"),
                    "successful_mission_final_soc_mean": float("nan"),
                    "successful_mission_final_soc_std": float("nan"),
                    "successful_mission_final_soc_ci95": float("nan"),
                    "successful_mission_max_temp_mean_c": float("nan"),
                    "successful_mission_max_temp_std_c": float("nan"),
                    "successful_mission_max_temp_ci95_c": float("nan"),
                }
            )
            continue

        scen_cols = ["total_energy_wh", "flight_duration_s", "final_soc", "max_temp_c"]
        succ_scen_df = succ_df.groupby("eval_seed", as_index=False)[scen_cols].mean()
        n_succ_scen = int(len(succ_scen_df))

        e_mean = float(succ_scen_df["total_energy_wh"].mean())
        e_std = float(succ_scen_df["total_energy_wh"].std(ddof=1)) if n_succ_scen > 1 else float("nan")
        e_ci = _ci95_halfwidth(e_std, n_succ_scen)

        t_mean = float(succ_scen_df["flight_duration_s"].mean())
        t_std = float(succ_scen_df["flight_duration_s"].std(ddof=1)) if n_succ_scen > 1 else float("nan")
        t_ci = _ci95_halfwidth(t_std, n_succ_scen)

        soc_mean = float(succ_scen_df["final_soc"].mean())
        soc_std = float(succ_scen_df["final_soc"].std(ddof=1)) if n_succ_scen > 1 else float("nan")
        soc_ci = _ci95_halfwidth(soc_std, n_succ_scen)

        temp_mean = float(succ_scen_df["max_temp_c"].mean())
        temp_std = float(succ_scen_df["max_temp_c"].std(ddof=1)) if n_succ_scen > 1 else float("nan")
        temp_ci = _ci95_halfwidth(temp_std, n_succ_scen)

        if has_seeds and num_seeds > 1:
            seed_succ = succ_df.groupby("training_seed", as_index=False)[["total_energy_wh", "flight_duration_s"]].mean()
            e_seed_std = float(seed_succ["total_energy_wh"].std(ddof=1)) if len(seed_succ) > 1 else float("nan")
            t_seed_std = float(seed_succ["flight_duration_s"].std(ddof=1)) if len(seed_succ) > 1 else float("nan")
        else:
            e_seed_std = 0.0
            t_seed_std = 0.0

        rows.append(
            {
                "algorithm": algo_name,
                "num_training_seeds": num_seeds,
                "total_eval_scenarios": total_scens,
                "feasible_scenarios": feas_scens,
                "infeasible_scenarios": infeas_scens,
                "feasible_runs_total": feasible_runs_total,
                "successful_mission_count": succ_count,
                "successful_unique_scenarios": n_succ_scen,
                "algorithm_failures": algorithm_failures,
                "infeasible_failures": infeasible_failures,
                "successful_mission_energy_mean_wh": e_mean,
                "successful_mission_energy_std_wh": e_std,
                "successful_mission_energy_ci95_wh": e_ci,
                "successful_mission_energy_seed_std_wh": e_seed_std,
                "successful_mission_duration_mean_s": t_mean,
                "successful_mission_duration_std_s": t_std,
                "successful_mission_duration_ci95_s": t_ci,
                "successful_mission_duration_seed_std_s": t_seed_std,
                "successful_mission_final_soc_mean": soc_mean,
                "successful_mission_final_soc_std": soc_std,
                "successful_mission_final_soc_ci95": soc_ci,
                "successful_mission_max_temp_mean_c": temp_mean,
                "successful_mission_max_temp_std_c": temp_std,
                "successful_mission_max_temp_ci95_c": temp_ci,
            }
        )

    return pd.DataFrame(rows)


def summarize_by_algorithm(all_episodes_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize metrics consistently across N scenarios while keeping seed variance separate."""
    if all_episodes_df.empty:
        return pd.DataFrame()

    metric_map = [
        ("mission_completion_rate", "mission_success", "mission_completion_rate"),
        ("total_energy", "total_energy_wh", "total_energy_mean_wh"),
        ("flight_duration", "flight_duration_s", "flight_duration_mean_s"),
        ("final_soc", "final_soc", "final_soc_mean"),
        ("episode_reward", "episode_reward", "episode_reward_mean"),
        ("max_temp", "max_temp_c", "max_temp_mean_c"),
    ]

    rows: list[dict[str, Any]] = []
    for algo_name, algo_df in all_episodes_df.groupby("algorithm", sort=False):
        work_df = algo_df.copy()
        work_df["mission_success"] = work_df["mission_success"].astype(float)
        has_feas = "scenario_feasible" in work_df.columns
        if has_feas:
            work_df["scenario_feasible"] = work_df["scenario_feasible"].astype(bool)

        eval_cols = ["mission_success", "total_energy_wh", "flight_duration_s", "final_soc", "episode_reward", "max_temp_c"]
        if has_feas:
            eval_cols.append("scenario_feasible")
        scenario_df = work_df.groupby("eval_seed", as_index=False)[eval_cols].mean()
        n_scen = int(len(scenario_df))

        if has_feas:
            feas_scen_df = scenario_df[scenario_df["scenario_feasible"] > 0.5]
            n_feas_scen = int(len(feas_scen_df))
            n_infeas_scen = n_scen - n_feas_scen
            infeasible_failures = int((~work_df.loc[~work_df["scenario_feasible"], "mission_success"].astype(bool)).sum())
            algorithm_failures = int((~work_df.loc[work_df["scenario_feasible"], "mission_success"].astype(bool)).sum())
        else:
            feas_scen_df = scenario_df
            n_feas_scen = n_scen
            n_infeas_scen = 0
            infeasible_failures = 0
            algorithm_failures = int((~work_df["mission_success"].astype(bool)).sum())

        has_seeds = "training_seed" in work_df.columns and work_df["training_seed"].notna().any()
        if has_seeds:
            seed_groups = [
                aggregate_policy_metrics(seed_df)
                for _, seed_df in work_df.groupby("training_seed", dropna=False)
            ]
            seed_table = pd.DataFrame(seed_groups)
            num_seeds = int(len(seed_groups))
        else:
            seed_table = pd.DataFrame([aggregate_policy_metrics(work_df)])
            num_seeds = 1

        row: dict[str, Any] = {
            "algorithm": algo_name,
            "num_training_seeds": num_seeds,
            "total_eval_scenarios": n_scen,
            "feasible_scenarios": n_feas_scen,
            "infeasible_scenarios": n_infeas_scen,
            "total_eval_runs": int(len(work_df)),
            "failed_mission_count": infeasible_failures + algorithm_failures,
            "infeasible_failures": infeasible_failures,
            "algorithm_failures": algorithm_failures,
        }

        feas_mean = float(feas_scen_df["mission_success"].mean()) if n_feas_scen > 0 else float("nan")
        feas_scen_std = float(feas_scen_df["mission_success"].std(ddof=1)) if n_feas_scen > 1 else 0.0
        feas_scen_ci95 = _ci95_halfwidth(feas_scen_std, n_feas_scen)
        feas_seed_std = float(seed_table["feasible_completion_rate"].std(ddof=1)) if num_seeds > 1 else 0.0
        feas_seed_ci95 = _ci95_halfwidth(feas_seed_std, num_seeds)

        row["feasible_completion_rate_mean"] = feas_mean
        row["feasible_completion_rate_scenario_std"] = feas_scen_std
        row["feasible_completion_rate_scenario_ci95"] = feas_scen_ci95
        row["feasible_completion_rate_seed_std"] = feas_seed_std
        row["feasible_completion_rate_seed_ci95"] = feas_seed_ci95

        for out_prefix, raw_col, seed_col in metric_map:
            unit_suffix = (
                "_wh" if out_prefix == "total_energy"
                else ("_s" if out_prefix == "flight_duration"
                      else ("_c" if out_prefix == "max_temp" else ""))
            )
            mean_val = float(scenario_df[raw_col].mean())
            scen_std = float(scenario_df[raw_col].std(ddof=1)) if n_scen > 1 else 0.0
            scen_ci95 = _ci95_halfwidth(scen_std, n_scen)
            seed_std = float(seed_table[seed_col].std(ddof=1)) if num_seeds > 1 else 0.0
            seed_ci95 = _ci95_halfwidth(seed_std, num_seeds)

            row[f"{out_prefix}_mean{unit_suffix}"] = mean_val
            row[f"{out_prefix}_scenario_std{unit_suffix}"] = scen_std
            row[f"{out_prefix}_scenario_ci95{unit_suffix}"] = scen_ci95
            row[f"{out_prefix}_seed_std{unit_suffix}"] = seed_std
            row[f"{out_prefix}_seed_ci95{unit_suffix}"] = seed_ci95

        row["max_temp_peak_c"] = float(work_df["max_temp_c"].max())
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    succ_df = summarize_successful_missions(all_episodes_df)
    if not succ_df.empty:
        succ_cols = [
            "algorithm",
            "successful_mission_count",
            "successful_unique_scenarios",
            "successful_mission_energy_mean_wh",
            "successful_mission_energy_std_wh",
            "successful_mission_energy_ci95_wh",
            "successful_mission_duration_mean_s",
            "successful_mission_duration_std_s",
            "successful_mission_duration_ci95_s",
            "successful_mission_final_soc_mean",
            "successful_mission_max_temp_mean_c",
        ]
        summary_df = summary_df.merge(succ_df[succ_cols], on="algorithm", how="left")

    return summary_df


def _walsh_hodges_lehmann_ci(diff: np.ndarray) -> tuple[float, float, float]:
    """Compute Hodges-Lehmann pseudomedian and compatible Walsh-average 95% CI.

    Operates on non-zero paired differences to match ``scipy.stats.wilcoxon(...,
    zero_method="wilcox")`` and applies tie correction to the rank-sum variance.
    """
    from scipy import stats

    nz = diff[~np.isclose(diff, 0.0)]
    n = int(len(nz))
    if n == 0:
        return 0.0, 0.0, 0.0

    walsh = np.sort(
        np.array([(nz[i] + nz[j]) / 2.0 for i in range(n) for j in range(i, n)], dtype=float)
    )
    hl = float(np.median(walsh))
    if n < 5:
        return hl, float(walsh[0]), float(walsh[-1])

    m_total = len(walsh)
    _, tie_counts = np.unique(np.abs(nz), return_counts=True)
    tie_corr = float(np.sum(tie_counts**3 - tie_counts))
    var_t = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr / 48.0
    se = math.sqrt(max(var_t, 1e-12))
    z = float(stats.norm.ppf(0.975))

    c_low = int(math.floor(n * (n + 1) / 4.0 - z * se))
    c_high = int(math.ceil(n * (n + 1) / 4.0 + z * se))
    c_low = max(0, min(m_total - 1, c_low))
    c_high = max(0, min(m_total - 1, c_high))
    return hl, float(walsh[c_low]), float(walsh[c_high])


def _clustered_sign_flip_permutation_p(diff: np.ndarray, seed: int = 0) -> tuple[float, float, str]:
    """Exact (or MC) scenario-clustered paired sign-flip permutation test on d_s = mean_k(X_sk) - Y_s."""
    nz = diff[~np.isclose(diff, 0.0)]
    m = int(len(nz))
    if m == 0:
        return 0.0, 1.0, "clustered_permutation_no_diff"

    obs_sum = float(np.sum(nz))
    abs_obs = abs(obs_sum)
    if m <= 16:
        count_extreme = 0
        total = 1 << m
        for mask in range(total):
            signs = np.array([1.0 if (mask >> k) & 1 else -1.0 for k in range(m)], dtype=float)
            if abs(float(np.sum(nz * signs))) >= abs_obs - 1e-12:
                count_extreme += 1
        return obs_sum, float(count_extreme / total), "clustered_sign_flip_exact"

    rng = np.random.default_rng(seed)
    n_perm = 20000
    signs_mat = rng.choice([-1.0, 1.0], size=(n_perm, m))
    perm_sums = np.abs(signs_mat @ nz)
    p_val = float((1 + np.sum(perm_sums >= abs_obs - 1e-12)) / (n_perm + 1))
    return obs_sum, p_val, "clustered_sign_flip_mc"


def _clustered_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile 95% bootstrap CI resampling independent scenario clusters."""
    n = len(diff)
    if n <= 1 or np.allclose(diff, diff[0]):
        val = float(np.mean(diff))
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def compute_paired_comparisons(
    all_episodes_df: pd.DataFrame,
    rl_algorithms: tuple[str, ...] = ("q_learning", "dqn", "ppo"),
    baselines: tuple[str, ...] = ("fixed_speed", "energy_efficient"),
) -> pd.DataFrame:
    """Run paired scenario-clustered statistical comparisons (with Holm correction).

    - Aggregates multi-seed RL runs per ``eval_seed`` prior to pairing so each scenario
      cluster contributes one paired difference ``d_s = mean_k(X_{s,k}) - Y_s``.
    - For continuous outcomes: uses Shapiro-Wilk normality check on ``d_s`` to select
      paired t-test (with Student-t 95% mean-difference CI) vs. Wilcoxon signed-rank test
      (with compatible Hodges-Lehmann location-shift estimate and Walsh 95% CI).
    - For mission completion: preserves all K=3 RL outcomes per scenario via an exact
      scenario-clustered paired sign-flip permutation test and scenario-cluster bootstrap
      95% CI rather than applying McNemar's test to thresholded fractional outcomes.
    - Compares successful-mission energy and duration strictly on matched scenarios where
      both compared policies succeeded on a physically feasible mission.
    """
    if all_episodes_df.empty:
        return pd.DataFrame()

    from scipy import stats

    work_df = all_episodes_df.copy()
    work_df["mission_success_num"] = work_df["mission_success"].astype(float)
    has_feas = "scenario_feasible" in work_df.columns
    if has_feas:
        work_df["scenario_feasible"] = work_df["scenario_feasible"].astype(bool)
    else:
        work_df["scenario_feasible"] = True

    outcome_specs = [
        ("episode_reward", "episode_reward", "reward", "all_scenarios", False, "positive (>0)"),
        ("total_energy_wh", "total_energy_wh", "Wh", "matched_feasible_successful", True, "negative (<0)"),
        ("flight_duration_s", "flight_duration_s", "s", "matched_feasible_successful", True, "negative (<0)"),
        ("mission_completion", "mission_success_num", "proportion", "all_scenarios", False, "positive (>0)"),
    ]

    all_rows: list[dict[str, Any]] = []
    present_algos = set(work_df["algorithm"].unique())

    for metric_name, col_name, units, scope, matched_succ_only, favors_rl_dir in outcome_specs:
        family_rows: list[dict[str, Any]] = []
        family_pvals: list[float] = []

        for rl_algo in rl_algorithms:
            for base_algo in baselines:
                if rl_algo not in present_algos or base_algo not in present_algos:
                    family_rows.append(
                        {
                            "comparison": f"{rl_algo} vs {base_algo}",
                            "rl_algorithm": rl_algo,
                            "baseline": base_algo,
                            "metric": metric_name,
                            "units": units,
                            "analysis_scope": scope,
                            "n_paired_scenarios": 0,
                            "n_nonzero_scenarios": 0,
                            "n_rl_better_scenarios": 0,
                            "n_base_better_scenarios": 0,
                            "rl_mean": float("nan"),
                            "baseline_mean": float("nan"),
                            "mean_paired_diff": float("nan"),
                            "std_paired_diff": float("nan"),
                            "primary_estimate": float("nan"),
                            "estimate_type": "unavailable",
                            "ci95_type": "unavailable",
                            "ci95_halfwidth": float("nan"),
                            "ci95_low": float("nan"),
                            "ci95_high": float("nan"),
                            "shapiro_p": float("nan"),
                            "test_used": "unavailable",
                            "test_statistic": float("nan"),
                            "p_value": float("nan"),
                            "favors_rl_direction": favors_rl_dir,
                            "exploratory_note": "Policy missing from evaluation dataset.",
                        }
                    )
                    family_pvals.append(float("nan"))
                    continue

                rl_sub = work_df[work_df["algorithm"] == rl_algo]
                b_sub = work_df[work_df["algorithm"] == base_algo]
                if matched_succ_only:
                    rl_sub = rl_sub[rl_sub["scenario_feasible"] & rl_sub["mission_success"].astype(bool)]
                    b_sub = b_sub[b_sub["scenario_feasible"] & b_sub["mission_success"].astype(bool)]

                rl_scen = rl_sub.groupby("eval_seed")[col_name].mean()
                b_scen = b_sub.groupby("eval_seed")[col_name].mean()
                common_seeds = rl_scen.index.intersection(b_scen.index)
                n_pair = int(len(common_seeds))

                if n_pair < 2:
                    rl_m = float(rl_scen.loc[common_seeds].mean()) if n_pair == 1 else float("nan")
                    b_m = float(b_scen.loc[common_seeds].mean()) if n_pair == 1 else float("nan")
                    diff_m = (rl_m - b_m) if n_pair == 1 else float("nan")
                    family_rows.append(
                        {
                            "comparison": f"{rl_algo} vs {base_algo}",
                            "rl_algorithm": rl_algo,
                            "baseline": base_algo,
                            "metric": metric_name,
                            "units": units,
                            "analysis_scope": scope,
                            "n_paired_scenarios": n_pair,
                            "n_nonzero_scenarios": 1 if (n_pair == 1 and not math.isclose(diff_m, 0.0)) else 0,
                            "n_rl_better_scenarios": 0,
                            "n_base_better_scenarios": 0,
                            "rl_mean": rl_m,
                            "baseline_mean": b_m,
                            "mean_paired_diff": diff_m,
                            "std_paired_diff": float("nan"),
                            "primary_estimate": diff_m,
                            "estimate_type": "insufficient_pairs",
                            "ci95_type": "insufficient_pairs",
                            "ci95_halfwidth": float("nan"),
                            "ci95_low": float("nan"),
                            "ci95_high": float("nan"),
                            "shapiro_p": float("nan"),
                            "test_used": "insufficient_pairs",
                            "test_statistic": float("nan"),
                            "p_value": float("nan"),
                            "favors_rl_direction": favors_rl_dir,
                            "exploratory_note": "Insufficient matched scenarios (n < 2) for paired inference.",
                        }
                    )
                    family_pvals.append(float("nan"))
                    continue

                x = rl_scen.loc[common_seeds].to_numpy(dtype=float)
                y = b_scen.loc[common_seeds].to_numpy(dtype=float)
                diff = x - y

                rl_mean = float(np.mean(x))
                base_mean = float(np.mean(y))
                mean_diff = float(np.mean(diff))
                std_diff = float(np.std(diff, ddof=1))

                n_nonzero = int(np.sum(~np.isclose(diff, 0.0)))
                if favors_rl_dir.startswith("positive"):
                    n_rl_better = int(np.sum(diff > 1e-12))
                    n_base_better = int(np.sum(diff < -1e-12))
                else:
                    n_rl_better = int(np.sum(diff < -1e-12))
                    n_base_better = int(np.sum(diff > 1e-12))

                shapiro_p = float("nan")

                if metric_name == "mission_completion":
                    stat_val, p_val, test_used = _clustered_sign_flip_permutation_p(diff, seed=0)
                    ci_low, ci_high = _clustered_bootstrap_ci(diff, n_boot=10000, seed=0)
                    primary_est = mean_diff
                    est_type = "clustered_mean_diff"
                    ci_type = "scenario_cluster_bootstrap"
                    ci_hw = float(0.5 * (ci_high - ci_low))
                else:
                    if np.allclose(diff, 0.0):
                        p_val = 1.0
                        stat_val = 0.0
                        test_used = "zero_difference"
                        primary_est = 0.0
                        est_type = "mean_diff"
                        ci_type = "student_t"
                        ci_hw = 0.0
                        ci_low = 0.0
                        ci_high = 0.0
                    else:
                        if n_pair >= 3 and np.std(diff) > 0.0:
                            shapiro_p = float(stats.shapiro(diff).pvalue)
                        if math.isfinite(shapiro_p) and shapiro_p >= 0.05 and n_pair >= 5:
                            res = stats.ttest_rel(x, y)
                            stat_val = float(res.statistic)
                            p_val = float(res.pvalue)
                            test_used = "paired_t"
                            primary_est = mean_diff
                            est_type = "mean_diff"
                            ci_type = "student_t"
                            ci_hw = _ci95_halfwidth(std_diff, n_pair)
                            ci_low = mean_diff - ci_hw
                            ci_high = mean_diff + ci_hw
                        else:
                            res = stats.wilcoxon(diff, zero_method="wilcox")
                            stat_val = float(res.statistic)
                            p_val = float(res.pvalue)
                            test_used = "wilcoxon_signed_rank"
                            primary_est, ci_low, ci_high = _walsh_hodges_lehmann_ci(diff)
                            est_type = "hodges_lehmann_pseudomedian"
                            ci_type = "walsh_hodges_lehmann"
                            ci_hw = float(0.5 * (ci_high - ci_low))

                note = (
                    "Scenario-level inference conditional on K=3 trained checkpoints "
                    "(does not generalize across arbitrary training seeds)."
                )
                if est_type == "hodges_lehmann_pseudomedian" and (
                    (primary_est * mean_diff < 0.0) and abs(mean_diff) > 1e-6
                ):
                    note += (
                        " Note: skewed paired differences cause mean_paired_diff and "
                        "Hodges-Lehmann location shift to have opposite signs."
                    )

                family_rows.append(
                    {
                        "comparison": f"{rl_algo} vs {base_algo}",
                        "rl_algorithm": rl_algo,
                        "baseline": base_algo,
                        "metric": metric_name,
                        "units": units,
                        "analysis_scope": scope,
                        "n_paired_scenarios": n_pair,
                        "n_nonzero_scenarios": n_nonzero,
                        "n_rl_better_scenarios": n_rl_better,
                        "n_base_better_scenarios": n_base_better,
                        "rl_mean": rl_mean,
                        "baseline_mean": base_mean,
                        "mean_paired_diff": mean_diff,
                        "std_paired_diff": std_diff,
                        "primary_estimate": primary_est,
                        "estimate_type": est_type,
                        "ci95_type": ci_type,
                        "ci95_halfwidth": ci_hw,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "shapiro_p": shapiro_p,
                        "test_used": test_used,
                        "test_statistic": stat_val,
                        "p_value": p_val,
                        "favors_rl_direction": favors_rl_dir,
                        "exploratory_note": note,
                    }
                )
                family_pvals.append(p_val)

        holm_p = holm_bonferroni(family_pvals)
        for row, hp in zip(family_rows, holm_p):
            row["p_value_holm"] = float(hp)
            row["significant_holm_05"] = bool(math.isfinite(hp) and hp < 0.05)
            all_rows.append(row)

    return pd.DataFrame(all_rows)


def action_distribution(trajectory_df: pd.DataFrame) -> dict[float, float]:
    """Return fraction of steps spent at each discrete UAV speed."""
    if trajectory_df.empty or "speed_mps" not in trajectory_df.columns:
        return {}
    steps = trajectory_df[trajectory_df["action"] >= 0] if "action" in trajectory_df.columns else trajectory_df
    if steps.empty:
        return {}
    counts = steps["speed_mps"].value_counts(normalize=True).to_dict()
    return {float(k): float(np.round(v, 4)) for k, v in sorted(counts.items())}


def compute_behavior_metrics(
    steps_df: pd.DataFrame,
    episodes_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute speed-selection, SoC-conditioned, distance-conditioned, and energy-by-speed stats."""
    valid_steps = steps_df[steps_df["action"] >= 0].copy() if not steps_df.empty else steps_df
    total_steps = int(len(valid_steps))

    if total_steps == 0:
        return {"total_decision_steps": 0}

    soc_col = "decision_soc" if "decision_soc" in valid_steps.columns else "soc"
    dist_col = "decision_dist_target_m" if "decision_dist_target_m" in valid_steps.columns else "distance_to_target_m"

    n_seeds = (
        int(episodes_df["training_seed"].nunique(dropna=True))
        if ("training_seed" in episodes_df.columns and episodes_df["training_seed"].notna().any())
        else 1
    )

    out: dict[str, Any] = {
        "num_training_seeds": n_seeds,
        "total_decision_steps": total_steps,
        "mean_decision_steps_per_seed": float(total_steps / max(1, n_seeds)),
        "mean_speed_mps": float(valid_steps["speed_mps"].mean()),
        "std_speed_mps": float(valid_steps["speed_mps"].std(ddof=1)) if total_steps > 1 else 0.0,
    }

    for act, spd in ((0, 5), (1, 10), (2, 15)):
        mask = valid_steps["action"] == act
        cnt = int(mask.sum())
        e_sum = float(valid_steps.loc[mask, "energy_step_wh"].sum())
        out[f"action_{act}_count"] = cnt
        out[f"action_{act}_frac"] = float(cnt / total_steps)
        out[f"energy_speed_{spd}_wh"] = e_sum
        out[f"mean_energy_speed_{spd}_per_seed_wh"] = float(e_sum / max(1, n_seeds))

    soc_bins = [
        ("soc_0_15", valid_steps[soc_col] < 0.15),
        ("soc_15_25", (valid_steps[soc_col] >= 0.15) & (valid_steps[soc_col] < 0.25)),
        ("soc_25_40", (valid_steps[soc_col] >= 0.25) & (valid_steps[soc_col] < 0.40)),
        ("soc_40_60", (valid_steps[soc_col] >= 0.40) & (valid_steps[soc_col] < 0.60)),
        ("soc_60_80", (valid_steps[soc_col] >= 0.60) & (valid_steps[soc_col] < 0.80)),
        ("soc_80_100", valid_steps[soc_col] >= 0.80),
        ("low_soc", valid_steps[soc_col] < 0.25),
        ("mid_soc", (valid_steps[soc_col] >= 0.25) & (valid_steps[soc_col] < 0.50)),
        ("high_soc", valid_steps[soc_col] >= 0.50),
    ]
    for label, mask in soc_bins:
        sub = valid_steps.loc[mask]
        out[f"{label}_steps"] = int(len(sub))
        out[f"{label}_mean_speed_mps"] = float(sub["speed_mps"].mean()) if len(sub) > 0 else float("nan")
        for act in (0, 1, 2):
            out[f"{label}_act{act}_frac"] = float((sub["action"] == act).mean()) if len(sub) > 0 else float("nan")

    dist_bins = [
        ("near_dist", valid_steps[dist_col] < 150.0),
        ("mid_dist", (valid_steps[dist_col] >= 150.0) & (valid_steps[dist_col] < 350.0)),
        ("far_dist", valid_steps[dist_col] >= 350.0),
    ]
    for label, mask in dist_bins:
        sub = valid_steps.loc[mask]
        out[f"{label}_steps"] = int(len(sub))
        out[f"{label}_mean_speed_mps"] = float(sub["speed_mps"].mean()) if len(sub) > 0 else float("nan")

    if not episodes_df.empty and "initial_soc" in episodes_df.columns:
        low_ep = episodes_df[episodes_df["initial_soc"] < 0.25]
        high_ep = episodes_df[episodes_df["initial_soc"] >= 0.25]
        out["completion_rate_low_init_soc"] = float(low_ep["mission_success"].mean()) if len(low_ep) > 0 else float("nan")
        out["completion_rate_high_init_soc"] = float(high_ep["mission_success"].mean()) if len(high_ep) > 0 else float("nan")
        if "scenario_feasible" in episodes_df.columns:
            feas_ep = episodes_df[episodes_df["scenario_feasible"].astype(bool)]
            infeas_ep = episodes_df[~episodes_df["scenario_feasible"].astype(bool)]
            out["feasible_runs"] = int(len(feas_ep))
            out["infeasible_runs"] = int(len(infeas_ep))
            out["algorithm_failures"] = int((~feas_ep["mission_success"].astype(bool)).sum())
            out["infeasible_failures"] = int((~infeas_ep["mission_success"].astype(bool)).sum())
            out["feasible_completion_rate"] = float(feas_ep["mission_success"].mean()) if len(feas_ep) > 0 else float("nan")
            low_feas_ep = feas_ep[feas_ep["initial_soc"] < 0.25]
            out["feasible_completion_rate_low_init_soc"] = (
                float(low_feas_ep["mission_success"].mean()) if len(low_feas_ep) > 0 else float("nan")
            )

    return out


def summarize_behavior_by_algorithm(
    all_steps_df: pd.DataFrame,
    all_episodes_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute policy behavior breakdown table across all evaluated algorithms."""
    if all_steps_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for algo_name, algo_steps in all_steps_df.groupby("algorithm", sort=False):
        algo_eps = all_episodes_df[all_episodes_df["algorithm"] == algo_name]
        row = {"algorithm": algo_name}
        row.update(compute_behavior_metrics(algo_steps, algo_eps))
        rows.append(row)
    return pd.DataFrame(rows)
