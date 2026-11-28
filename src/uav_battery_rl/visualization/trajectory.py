"""2D UAV route and waypoint trajectory plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


def plot_trajectory(
    trajectory_df: pd.DataFrame,
    home: np.ndarray | list[float],
    waypoints: np.ndarray | list[list[float]],
    title: str = "2D UAV Mission Trajectory",
    arena_width_m: float = 500.0,
    arena_height_m: float = 500.0,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot a single UAV mission trajectory with home, waypoints, and speed coloring."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=150)

    home_arr = np.asarray(home, dtype=float)
    wps_arr = np.asarray(waypoints, dtype=float)

    x = trajectory_df["x_m"].to_numpy()
    y = trajectory_df["y_m"].to_numpy()
    speeds = trajectory_df["speed_mps"].to_numpy()

    ax.plot(x, y, color="#1f77b4", linewidth=2.0, alpha=0.8, label="Flight Path", zorder=2)
    if len(x) > 1:
        sc = ax.scatter(
            x[1:],
            y[1:],
            c=speeds[1:],
            cmap="viridis",
            vmin=5.0,
            vmax=15.0,
            s=36,
            zorder=3,
            label="Step Positions",
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Flight Speed (m/s)")

    ax.scatter(
        home_arr[0],
        home_arr[1],
        marker="s",
        s=120,
        color="#2ca02c",
        edgecolors="black",
        zorder=5,
        label="Home (0, 0)",
    )
    ax.scatter(
        wps_arr[:, 0],
        wps_arr[:, 1],
        marker="^",
        s=110,
        color="#d62728",
        edgecolors="black",
        zorder=5,
        label="Waypoints (1–4)",
    )
    for idx, (wx, wy) in enumerate(wps_arr, start=1):
        ax.annotate(
            f"WP{idx}",
            (wx, wy),
            textcoords="offset points",
            xytext=(7, 7),
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlim(-20.0, arena_width_m + 20.0)
    ax.set_ylim(-20.0, arena_height_m + 20.0)
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", frameon=True)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig


def plot_trajectory_comparison(
    trajectories: dict[str, pd.DataFrame],
    home: np.ndarray | list[float],
    waypoints: np.ndarray | list[list[float]],
    title: str = "Common Predetermined Mission Route",
    arena_width_m: float = 500.0,
    arena_height_m: float = 500.0,
    save_path: str | Path | None = None,
) -> Figure:
    """Overlay trajectories showing the common predetermined waypoint-to-home route."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=150)

    home_arr = np.asarray(home, dtype=float)
    wps_arr = np.asarray(waypoints, dtype=float)
    colors = ["#7f7f7f", "#17becf", "#1f77b4", "#ff7f0e", "#2ca02c"]

    for idx, (label, df) in enumerate(trajectories.items()):
        color = colors[idx % len(colors)]
        ax.plot(
            df["x_m"].to_numpy(),
            df["y_m"].to_numpy(),
            linewidth=2.0,
            alpha=0.85,
            color=color,
            label=label,
        )

    ax.scatter(
        home_arr[0],
        home_arr[1],
        marker="s",
        s=120,
        color="#2ca02c",
        edgecolors="black",
        zorder=5,
        label="Home (0, 0)",
    )
    ax.scatter(
        wps_arr[:, 0],
        wps_arr[:, 1],
        marker="^",
        s=110,
        color="#d62728",
        edgecolors="black",
        zorder=5,
        label="Waypoints",
    )
    for idx, (wx, wy) in enumerate(wps_arr, start=1):
        ax.annotate(f"WP{idx}", (wx, wy), textcoords="offset points", xytext=(6, 6), fontsize=9)

    ax.set_xlim(-20.0, arena_width_m + 20.0)
    ax.set_ylim(-20.0, arena_height_m + 20.0)
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", frameon=True)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig


def plot_speed_vs_cumulative_distance(
    trajectories: dict[str, pd.DataFrame],
    title: str = "Flight Speed Profile vs. Cumulative Distance (Eval Seed 1000)",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot selected speed (m/s) versus cumulative distance (m) for each policy."""
    items = list(trajectories.items())
    n_policies = len(items)
    fig, axes = plt.subplots(
        n_policies,
        1,
        figsize=(10.5, 2.0 * max(1, n_policies)),
        dpi=150,
        sharex=True,
        sharey=True,
    )
    axes_list = np.atleast_1d(axes).ravel()
    palette = ["#7f7f7f", "#17becf", "#1f77b4", "#ff7f0e", "#2ca02c"]

    max_dist = 0.0
    for idx, (ax, (label, df)) in enumerate(zip(axes_list, items)):
        coords = df[["x_m", "y_m"]].to_numpy(dtype=float)
        diffs = np.diff(coords, axis=0)
        seg_dists = np.hypot(diffs[:, 0], diffs[:, 1])
        cum_dist = np.concatenate([[0.0], np.cumsum(seg_dists)])
        max_dist = max(max_dist, float(cum_dist[-1]))

        speeds = df["speed_mps"].to_numpy(dtype=float)
        # Step k>=1 applies speed[k] over interval [cum_dist[k-1], cum_dist[k]]
        step_x = cum_dist
        step_y = np.concatenate([speeds[1:2], speeds[1:]]) if len(speeds) > 1 else speeds
        color = palette[idx % len(palette)]
        ax.step(step_x, step_y, where="pre", color=color, linewidth=2.2)
        ax.fill_between(step_x, 0.0, step_y, step="pre", color=color, alpha=0.14)

        # Mark waypoint completion distances
        if "waypoints_completed" in df.columns:
            wp_vals = df["waypoints_completed"].to_numpy()
            for wp_idx in range(1, 5):
                hits = np.where(wp_vals >= wp_idx)[0]
                if len(hits) > 0:
                    d_hit = cum_dist[hits[0]]
                    ax.axvline(d_hit, color="black", linestyle=":", alpha=0.45, linewidth=1.0)
                    if idx == 0:
                        ax.text(d_hit, 15.6, f"WP{wp_idx}", ha="center", va="bottom", fontsize=7.5)

        total_e = float(df["total_energy_wh"].iloc[-1])
        total_t = float(df["time_s"].iloc[-1])
        ax.set_ylabel("Speed (m/s)")
        ax.set_ylim(2.0, 17.5)
        ax.set_yticks([5.0, 10.0, 15.0])
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_title(f"{label}  |  Energy: {total_e:.2f} Wh, Duration: {total_t:.0f} s", loc="left", fontsize=9.5, fontweight="bold")

    axes_list[-1].set_xlim(0.0, max_dist * 1.02 if max_dist > 0 else 100.0)
    axes_list[-1].set_xlabel("Cumulative Mission Distance Traveled (m)")
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig
