"""2D UAV flight trajectory animation and frame-by-frame replay utilities."""

from __future__ import annotations

from pathlib import Path

from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


def render_trajectory_frame(
    trajectory_df: pd.DataFrame,
    home: np.ndarray | list[float],
    waypoints: np.ndarray | list[list[float]],
    frame_idx: int,
    arena_width_m: float = 500.0,
    arena_height_m: float = 500.0,
    title: str = "UAV Trajectory Replay",
) -> Figure:
    """Render a single replay snapshot up to ``frame_idx`` for interactive dashboards."""
    fig, ax = plt.subplots(figsize=(6.8, 6.0), dpi=120)
    home_arr = np.asarray(home, dtype=float)
    wps_arr = np.asarray(waypoints, dtype=float)

    idx = max(0, min(int(frame_idx), len(trajectory_df) - 1))
    sub = trajectory_df.iloc[: idx + 1]
    row = trajectory_df.iloc[idx]

    wp_done = int(row["waypoints_completed"])
    returning_home = bool(row["returning_home"])

    ax.plot(sub["x_m"], sub["y_m"], color="#1f77b4", linewidth=2.2, label="Flown Path", zorder=2)

    # Plot waypoints colored by completion status
    for wp_i, (wx, wy) in enumerate(wps_arr):
        if wp_i < wp_done:
            color, marker, lbl = "#2ca02c", "o", "Visited WP" if wp_i == 0 else None
        elif (not returning_home) and wp_i == wp_done:
            color, marker, lbl = "#ff7f0e", "*", "Active Target"
        else:
            color, marker, lbl = "#d62728", "^", "Pending WP" if wp_i == wp_done + 1 else None
        size = 180 if marker == "*" else 100
        ax.scatter(wx, wy, c=color, marker=marker, s=size, edgecolors="black", zorder=4, label=lbl)
        ax.annotate(f"WP{wp_i + 1}", (wx, wy), textcoords="offset points", xytext=(7, 7), fontsize=9)

    home_color = "#ff7f0e" if returning_home else "#2ca02c"
    ax.scatter(
        home_arr[0],
        home_arr[1],
        marker="s",
        s=130,
        color=home_color,
        edgecolors="black",
        zorder=5,
        label="Home (Target)" if returning_home else "Home (0, 0)",
    )
    ax.scatter(
        row["x_m"],
        row["y_m"],
        marker="D",
        s=110,
        color="#1f77b4",
        edgecolors="black",
        zorder=6,
        label=f"UAV (v={row['speed_mps']:.0f} m/s)",
    )

    ax.set_xlim(-20.0, arena_width_m + 20.0)
    ax.set_ylim(-20.0, arena_height_m + 20.0)
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_title(f"{title} | t={row['time_s']:.0f}s | SoC={row['soc']*100:.1f}%")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


def animate_uav_trajectory(
    trajectory_df: pd.DataFrame,
    home: np.ndarray | list[float],
    waypoints: np.ndarray | list[list[float]],
    save_path: str | Path | None = None,
    fps: int = 4,
    arena_width_m: float = 500.0,
    arena_height_m: float = 500.0,
    title: str = "UAV Trajectory Animation",
) -> FuncAnimation:
    """Create a Matplotlib ``FuncAnimation`` of the UAV flight and optionally save GIF."""
    fig, ax = plt.subplots(figsize=(6.8, 6.0), dpi=120)
    home_arr = np.asarray(home, dtype=float)
    wps_arr = np.asarray(waypoints, dtype=float)

    ax.set_xlim(-20.0, arena_width_m + 20.0)
    ax.set_ylim(-20.0, arena_height_m + 20.0)
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_aspect("equal", adjustable="box")

    ax.scatter(home_arr[0], home_arr[1], marker="s", s=120, color="#2ca02c", edgecolors="black", label="Home")
    ax.scatter(wps_arr[:, 0], wps_arr[:, 1], marker="^", s=100, color="#d62728", edgecolors="black", label="Waypoints")
    for idx, (wx, wy) in enumerate(wps_arr, start=1):
        ax.annotate(f"WP{idx}", (wx, wy), textcoords="offset points", xytext=(6, 6), fontsize=9)

    (line,) = ax.plot([], [], color="#1f77b4", linewidth=2.0, label="Path")
    (uav_pt,) = ax.plot([], [], marker="D", markersize=9, color="#1f77b4", markeredgecolor="black", linestyle="None")
    ax.legend(loc="upper right", fontsize=8)

    x_data = trajectory_df["x_m"].to_numpy()
    y_data = trajectory_df["y_m"].to_numpy()

    def _update(frame: int) -> tuple:
        line.set_data(x_data[: frame + 1], y_data[: frame + 1])
        uav_pt.set_data([x_data[frame]], [y_data[frame]])
        row = trajectory_df.iloc[frame]
        ax.set_title(f"{title} | t={row['time_s']:.0f}s | SoC={row['soc']*100:.1f}%")
        return line, uav_pt

    anim = FuncAnimation(fig, _update, frames=len(trajectory_df), interval=int(1000 / max(1, fps)), blit=False)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        anim.save(str(out), writer=PillowWriter(fps=fps))

    return anim
