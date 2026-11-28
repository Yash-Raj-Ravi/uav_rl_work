"""Training reward curves, statistical comparison charts, and speed-vs-SoC behavior plots."""

from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


ALGO_DISPLAY_NAMES: dict[str, str] = {
    "fixed_speed": "Fixed Speed (15 m/s)",
    "energy_efficient": "Energy-Efficient (10 m/s)",
    "q_learning": "Tabular Q-Learning",
    "dqn": "DQN",
    "ppo": "PPO",
}

ALGO_COLORS: dict[str, str] = {
    "fixed_speed": "#7f7f7f",
    "energy_efficient": "#17becf",
    "q_learning": "#1f77b4",
    "dqn": "#ff7f0e",
    "ppo": "#2ca02c",
}


def _display_name(algo_key: str) -> str:
    return ALGO_DISPLAY_NAMES.get(algo_key, algo_key)


def _algo_color(algo_key: str, fallback_idx: int = 0) -> str:
    fallback = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]
    return ALGO_COLORS.get(algo_key, fallback[fallback_idx % len(fallback)])


def _group_logs_by_algorithm(
    train_logs: dict[str, pd.DataFrame],
) -> dict[str, list[pd.DataFrame]]:
    """Group per-seed training log DataFrames by canonical algorithm key."""
    grouped: dict[str, list[pd.DataFrame]] = {}
    for raw_label, df in train_logs.items():
        if df.empty:
            continue
        algo_key = re.sub(r"_seed\d+.*$", "", raw_label)
        grouped.setdefault(algo_key, []).append(df)
    return grouped


def plot_training_curves(
    train_logs: dict[str, pd.DataFrame],
    rolling_window: int = 100,
    title: str = "Aggregate RL Training Reward Curves Across Seeds",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot one aggregate 100-episode moving-average curve with ±1 SD seed shading per algorithm."""
    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=150)
    grouped = _group_logs_by_algorithm(train_logs)

    ordered_keys = [k for k in ("q_learning", "dqn", "ppo") if k in grouped] + [
        k for k in grouped if k not in ("q_learning", "dqn", "ppo")
    ]

    for idx, algo_key in enumerate(ordered_keys):
        seed_dfs = grouped[algo_key]
        min_len = min(len(df) for df in seed_dfs)
        if min_len == 0:
            continue

        ma_matrix = np.vstack(
            [
                df["episode_reward"]
                .iloc[:min_len]
                .rolling(window=max(1, min(rolling_window, min_len)), min_periods=1)
                .mean()
                .to_numpy(dtype=float)
                for df in seed_dfs
            ]
        )
        episodes = np.arange(1, min_len + 1)
        mean_curve = np.mean(ma_matrix, axis=0)
        color = _algo_color(algo_key, idx)
        n_seeds = len(seed_dfs)
        label = f"{_display_name(algo_key)} (n={n_seeds} seeds)"

        ax.plot(episodes, mean_curve, color=color, linewidth=2.2, label=label)
        if n_seeds > 1:
            std_curve = np.std(ma_matrix, axis=0, ddof=1)
            ax.fill_between(
                episodes,
                mean_curve - std_curve,
                mean_curve + std_curve,
                color=color,
                alpha=0.18,
            )

    ax.set_xlabel("Training Episode (Common Range Across Seeds)")
    ax.set_ylabel(f"Episode Return ({rolling_window}-Episode Moving Average)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    if ordered_keys:
        ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig


def plot_algorithm_comparison(
    summary_df: pd.DataFrame,
    title: str = "RL vs. Baseline Performance Comparison",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot consistent scenario-paired comparisons with 95% CI across N evaluation scenarios."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=150)
    algos = summary_df["algorithm"].tolist()
    labels = [_display_name(a) for a in algos]
    x = np.arange(len(algos))
    bar_colors = [_algo_color(a, i) for i, a in enumerate(algos)]

    ax0 = axes[0, 0]
    overall_rates = summary_df["mission_completion_rate_mean"].to_numpy(dtype=float) * 100.0
    overall_ci = (
        summary_df["mission_completion_rate_scenario_ci95"].to_numpy(dtype=float) * 100.0
        if "mission_completion_rate_scenario_ci95" in summary_df.columns
        else np.zeros_like(overall_rates)
    )
    if "feasible_completion_rate_mean" in summary_df.columns:
        feas_rates = summary_df["feasible_completion_rate_mean"].to_numpy(dtype=float) * 100.0
        feas_ci = summary_df["feasible_completion_rate_scenario_ci95"].to_numpy(dtype=float) * 100.0
        w = 0.36
        ax0.bar(
            x - w / 2,
            overall_rates,
            width=w,
            yerr=overall_ci,
            capsize=3,
            color=bar_colors,
            edgecolor="black",
            alpha=0.65,
            label="All Scenarios (N=30)",
        )
        ax0.bar(
            x + w / 2,
            feas_rates,
            width=w,
            yerr=feas_ci,
            capsize=3,
            color=bar_colors,
            edgecolor="black",
            hatch="//",
            alpha=0.95,
            label="Feasible Only (N=29)",
        )
        if "algorithm_failures" in summary_df.columns:
            for xi, fr, fci, af in zip(x, feas_rates, feas_ci, summary_df["algorithm_failures"].to_numpy()):
                y_pos = min(107.0, fr + float(np.nan_to_num(fci, nan=0.0)) + 1.5)
                ax0.text(
                    xi + w / 2,
                    y_pos,
                    f"alg fail={int(af)}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax0.legend(loc="lower right", fontsize=8, frameon=True)
    else:
        ax0.bar(x, overall_rates, yerr=overall_ci, capsize=4, color=bar_colors, edgecolor="black", alpha=0.88)

    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax0.set_ylim(0.0, 114.0)
    ax0.set_ylabel("Completion Rate (%)")
    ax0.set_title("Mission Completion (All vs. Physically Feasible)")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.4)

    panels = [
        (axes[0, 1], "total_energy_mean_wh", "total_energy_scenario_ci95_wh", "total_energy_std_wh", "Energy (Wh)", "Total Energy Consumption"),
        (axes[1, 0], "flight_duration_mean_s", "flight_duration_scenario_ci95_s", "flight_duration_std_s", "Duration (s)", "Total Flight Duration"),
        (axes[1, 1], "episode_reward_mean", "episode_reward_scenario_ci95", "episode_reward_std", "Episode Return", "Mean Episode Reward"),
    ]

    for ax, mean_col, ci_col, legacy_std_col, ylabel, panel_title in panels:
        means = summary_df[mean_col].to_numpy(dtype=float)
        if ci_col in summary_df.columns:
            errs = summary_df[ci_col].to_numpy(dtype=float)
        elif legacy_std_col in summary_df.columns:
            errs = summary_df[legacy_std_col].to_numpy(dtype=float)
        else:
            errs = np.zeros_like(means)
        errs = np.nan_to_num(errs, nan=0.0)

        ax.bar(x, means, yerr=errs, capsize=4, color=bar_colors, edgecolor="black", alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    n_scen = (
        int(summary_df["total_eval_scenarios"].iloc[0])
        if "total_eval_scenarios" in summary_df.columns and not summary_df.empty
        else 30
    )
    fig.suptitle(
        f"{title}\n(Error bars: 95% CI across N={n_scen} evaluation scenarios; RL values paired by seed across 3 models)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig


def plot_speed_vs_soc(
    all_steps_df: pd.DataFrame,
    title: str = "Mean Selected UAV Flight Speed vs. Battery SoC",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot mean selected speed across battery SoC bins for all policies."""
    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=150)

    valid = all_steps_df[all_steps_df["action"] >= 0].copy() if not all_steps_df.empty else all_steps_df
    soc_col = "decision_soc" if "decision_soc" in valid.columns else "soc"

    bin_edges = np.array([0.0, 0.15, 0.25, 0.40, 0.60, 0.80, 1.01])
    bin_centers = 0.5 * (bin_edges[:-1] + np.minimum(bin_edges[1:], 1.0)) * 100.0
    valid["soc_bin"] = np.digitize(valid[soc_col].to_numpy(), bin_edges, right=False) - 1

    for idx, (algo_name, grp) in enumerate(valid.groupby("algorithm", sort=False)):
        means = []
        xs = []
        for b_idx, center in enumerate(bin_centers):
            sub = grp[grp["soc_bin"] == b_idx]
            if len(sub) > 0:
                xs.append(center)
                means.append(float(sub["speed_mps"].mean()))
        if xs:
            ax.plot(
                xs,
                means,
                marker="o",
                linewidth=2.2,
                markersize=6,
                color=_algo_color(algo_name, idx),
                label=_display_name(algo_name),
            )

    ax.set_xlabel("Battery State of Charge (%)")
    ax.set_ylabel("Mean Selected Speed (m/s)")
    ax.set_ylim(4.0, 16.0)
    ax.set_yticks([5.0, 10.0, 15.0])
    ax.set_xlim(0.0, 100.0)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig


def plot_action_proportions_vs_soc(
    all_steps_df: pd.DataFrame,
    title: str = "Speed Action Proportions Across Battery SoC Ranges (with Sample Counts)",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot stacked proportions of 5, 10, and 15 m/s actions across SoC bins per policy."""
    valid = all_steps_df[all_steps_df["action"] >= 0].copy() if not all_steps_df.empty else all_steps_df
    soc_col = "decision_soc" if "decision_soc" in valid.columns else "soc"

    bin_edges = np.array([0.0, 0.15, 0.25, 0.40, 0.60, 0.80, 1.01])
    bin_labels = ["0–15%", "15–25%", "25–40%", "40–60%", "60–80%", "80–100%"]
    valid["soc_bin"] = np.digitize(valid[soc_col].to_numpy(), bin_edges, right=False) - 1

    algos = list(valid.groupby("algorithm", sort=False).groups.keys())
    n_algos = len(algos)
    ncols = 3
    nrows = int(np.ceil(max(1, n_algos) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.0, 4.3 * nrows), dpi=150, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    action_colors = {0: "#4c78a8", 1: "#f58518", 2: "#e45756"}
    action_labels = {0: "5 m/s (Action 0)", 1: "10 m/s (Action 1)", 2: "15 m/s (Action 2)"}
    x = np.arange(len(bin_labels))

    for ax, algo_name in zip(axes_flat, algos):
        grp = valid[valid["algorithm"] == algo_name]
        bottoms = np.zeros(len(bin_labels), dtype=float)
        counts = np.array([int((grp["soc_bin"] == b).sum()) for b in range(len(bin_labels))])

        for act in (0, 1, 2):
            props = np.array(
                [
                    float((grp.loc[grp["soc_bin"] == b, "action"] == act).mean() * 100.0)
                    if counts[b] > 0
                    else 0.0
                    for b in range(len(bin_labels))
                ]
            )
            ax.bar(
                x,
                props,
                bottom=bottoms,
                width=0.68,
                color=action_colors[act],
                edgecolor="white",
                linewidth=0.6,
                label=action_labels[act],
            )
            bottoms += props

        for xi, n_cnt in enumerate(counts):
            ax.text(xi, 102.0, f"n={n_cnt}", ha="center", va="bottom", fontsize=7.5, rotation=0)

        ax.set_xticks(x)
        ax.set_xticklabels(bin_labels, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 115.0)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(_display_name(algo_name), fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    for ax in axes_flat[n_algos:]:
        ax.axis("off")

    for r in range(nrows):
        axes_flat[r * ncols].set_ylabel("Action Share (%)")
    for ax in axes_flat[:n_algos]:
        ax.set_xlabel("Battery SoC Range")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower right" if n_algos < nrows * ncols else "upper center",
        ncol=1 if n_algos < nrows * ncols else 3,
        bbox_to_anchor=(0.94, 0.16) if n_algos < nrows * ncols else (0.5, 0.99),
        frameon=True,
        fontsize=9.5,
    )
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig


def plot_successful_mission_comparison(
    successful_df: pd.DataFrame,
    title: str = "Successful Physically-Feasible Missions: Energy & Flight Duration",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot energy and duration strictly over successful feasible missions with sample counts and 95% CIs."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=150)
    algos = successful_df["algorithm"].tolist()
    labels = [_display_name(a) for a in algos]
    x = np.arange(len(algos))
    bar_colors = [_algo_color(a, i) for i, a in enumerate(algos)]

    panels = [
        (
            axes[0],
            "successful_mission_energy_mean_wh",
            "successful_mission_energy_ci95_wh",
            "Energy Consumption (Wh)",
            "Successful-Mission Energy Consumption",
        ),
        (
            axes[1],
            "successful_mission_duration_mean_s",
            "successful_mission_duration_ci95_s",
            "Flight Duration (s)",
            "Successful-Mission Flight Duration",
        ),
    ]

    succ_runs = successful_df["successful_mission_count"].to_numpy(dtype=int)
    succ_scens = successful_df["successful_unique_scenarios"].to_numpy(dtype=int)
    feas_runs = successful_df["feasible_runs_total"].to_numpy(dtype=int)

    for ax, mean_col, ci_col, ylabel, panel_title in panels:
        means = np.nan_to_num(successful_df[mean_col].to_numpy(dtype=float), nan=0.0)
        cis = np.nan_to_num(successful_df[ci_col].to_numpy(dtype=float), nan=0.0)

        ax.bar(x, means, yerr=cis, capsize=4, color=bar_colors, edgecolor="black", alpha=0.88)
        top_max = float(np.max(means + cis)) if len(means) > 0 else 1.0
        for xi, m_val, ci_val, sr, fr, ss in zip(x, means, cis, succ_runs, feas_runs, succ_scens):
            ax.text(
                xi,
                m_val + ci_val + top_max * 0.025,
                f"runs={sr}/{fr}\n(n={ss} scen)",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, top_max * 1.24 if top_max > 0 else 1.0)
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        f"{title}\n(Failed and physically infeasible episodes excluded; error bars: 95% scenario CI)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig


def plot_paired_policy_comparison(
    paired_df: pd.DataFrame,
    title: str = "Paired Policy Comparisons (RL − Baseline) with 95% CI & Holm Correction",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot paired difference dot-and-CI panels across reward, matched energy, and matched duration."""
    metric_panels = [
        ("episode_reward", "Reward Difference (ΔR)", "← Favors Baseline  |  Favors RL →"),
        ("total_energy_wh", "Matched Energy Diff (Wh)", "← Favors RL (Less Energy)  |  Favors Baseline →"),
        ("flight_duration_s", "Matched Duration Diff (s)", "← Favors RL (Faster)  |  Favors Baseline →"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6), dpi=150, sharey=True)

    pair_order = [
        ("q_learning", "fixed_speed"),
        ("q_learning", "energy_efficient"),
        ("dqn", "fixed_speed"),
        ("dqn", "energy_efficient"),
        ("ppo", "fixed_speed"),
        ("ppo", "energy_efficient"),
    ]
    y_labels = [f"{_display_name(r)} vs.\n{_display_name(b)}" for r, b in pair_order]
    y_pos = np.arange(len(pair_order))[::-1]

    for ax, (metric_key, xlabel, dir_caption) in zip(axes, metric_panels):
        sub = paired_df[paired_df["metric"] == metric_key]
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2, alpha=0.8)

        x_vals = []
        for yi, (rl_k, base_k) in zip(y_pos, pair_order):
            row_df = sub[(sub["rl_algorithm"] == rl_k) & (sub["baseline"] == base_k)]
            if row_df.empty:
                continue
            r = row_df.iloc[0]
            est = float(r.get("primary_estimate", r["mean_paired_diff"]))
            ci_lo = float(r["ci95_low"])
            ci_hi = float(r["ci95_high"])
            mean_d = float(r["mean_paired_diff"])
            est_type = str(r.get("estimate_type", "mean_diff"))
            if not (np.isfinite(est) and np.isfinite(ci_lo) and np.isfinite(ci_hi)):
                continue
            err_low = max(0.0, est - ci_lo)
            err_high = max(0.0, ci_hi - est)
            x_vals.extend([ci_lo, ci_hi])
            if np.isfinite(mean_d):
                x_vals.append(mean_d)
            color = _algo_color(rl_k)
            is_sig = bool(r.get("significant_holm_05", False))
            marker = "D" if is_sig else "o"
            ax.errorbar(
                est,
                yi,
                xerr=[[err_low], [err_high]],
                fmt=marker,
                color=color,
                ecolor=color,
                elinewidth=2.0,
                capsize=4,
                markersize=7,
            )
            if est_type == "hodges_lehmann_pseudomedian" and np.isfinite(mean_d):
                ax.plot(
                    mean_d,
                    yi,
                    marker="s",
                    markersize=5.5,
                    markerfacecolor="white",
                    markeredgecolor=color,
                    markeredgewidth=1.4,
                    linestyle="None",
                    zorder=5,
                )
            n_pair = int(r["n_paired_scenarios"])
            p_h = float(r.get("p_value_holm", float("nan")))
            sig_tag = "*" if is_sig else "ns"
            short_type = "HL" if est_type == "hodges_lehmann_pseudomedian" else "μ"
            ann = (
                f"{short_type}={est:+.2f} (n={n_pair}, pH={p_h:.3g}, {sig_tag})"
                if np.isfinite(p_h)
                else f"n={n_pair}"
            )
            ax.text(
                est,
                yi + 0.21,
                ann,
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if is_sig else "normal",
            )

        if x_vals:
            lo = min(min(x_vals), 0.0)
            hi = max(max(x_vals), 0.0)
            span = max(hi - lo, 1e-3)
            ax.set_xlim(lo - 0.22 * span, hi + 0.22 * span)

        ax.set_ylim(-0.7, len(pair_order) - 0.25)
        ax.set_xlabel(f"{xlabel}\n{dir_caption}", fontsize=8.8)
        ax.set_title(metric_key.replace("_", " ").title(), fontweight="bold")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.grid(True, axis="y", linestyle=":", alpha=0.25)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(y_labels, fontsize=8.8)

    fig.suptitle(
        f"{title}\n(μ = Mean ± t-CI; HL = Hodges-Lehmann ± Walsh CI; □ = Raw Mean if skewed; ◆ / * = Holm p < 0.05)",
        fontsize=11.3,
        fontweight="bold",
    )
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig
