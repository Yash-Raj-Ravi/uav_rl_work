"""Battery telemetry plotting utilities (SoC, voltage, current, temperature)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd


def _plot_single_series(
    time_s: pd.Series,
    values: pd.Series,
    ylabel: str,
    title: str,
    color: str,
    save_path: str | Path | None = None,
) -> Figure:
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=150)
    ax.plot(time_s, values, color=color, linewidth=2.0)
    ax.set_xlabel("Flight Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig


def plot_soc_vs_time(
    trajectory_df: pd.DataFrame,
    title: str = "Battery State of Charge vs. Time",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot battery SoC (%) against flight time."""
    return _plot_single_series(
        trajectory_df["time_s"],
        trajectory_df["soc"] * 100.0,
        ylabel="State of Charge (%)",
        title=title,
        color="#2ca02c",
        save_path=save_path,
    )


def plot_voltage_vs_time(
    trajectory_df: pd.DataFrame,
    title: str = "Battery Terminal Voltage vs. Time",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot terminal voltage (V) against flight time."""
    return _plot_single_series(
        trajectory_df["time_s"],
        trajectory_df["voltage_v"],
        ylabel="Terminal Voltage (V)",
        title=title,
        color="#1f77b4",
        save_path=save_path,
    )


def plot_current_vs_time(
    trajectory_df: pd.DataFrame,
    title: str = "Battery Discharge Current vs. Time",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot discharge current (A) against flight time."""
    return _plot_single_series(
        trajectory_df["time_s"],
        trajectory_df["current_a"],
        ylabel="Current (A)",
        title=title,
        color="#ff7f0e",
        save_path=save_path,
    )


def plot_temperature_vs_time(
    trajectory_df: pd.DataFrame,
    title: str = "Battery Temperature vs. Time",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot battery temperature (°C) against flight time."""
    return _plot_single_series(
        trajectory_df["time_s"],
        trajectory_df["temp_c"],
        ylabel="Temperature (°C)",
        title=title,
        color="#d62728",
        save_path=save_path,
    )


def plot_battery_telemetry(
    trajectory_df: pd.DataFrame,
    title: str = "Battery Telemetry Overview",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot 2x2 grid of SoC, terminal voltage, current, and temperature vs. time."""
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.5), dpi=150, sharex=True)
    t = trajectory_df["time_s"]

    axes[0, 0].plot(t, trajectory_df["soc"] * 100.0, color="#2ca02c", linewidth=2.0)
    axes[0, 0].set_ylabel("State of Charge (%)")
    axes[0, 0].set_title("State of Charge (SoC)")
    axes[0, 0].grid(True, linestyle="--", alpha=0.4)

    axes[0, 1].plot(t, trajectory_df["voltage_v"], color="#1f77b4", linewidth=2.0)
    axes[0, 1].set_ylabel("Voltage (V)")
    axes[0, 1].set_title("Terminal Voltage")
    axes[0, 1].grid(True, linestyle="--", alpha=0.4)

    axes[1, 0].plot(t, trajectory_df["current_a"], color="#ff7f0e", linewidth=2.0)
    axes[1, 0].set_xlabel("Flight Time (s)")
    axes[1, 0].set_ylabel("Current (A)")
    axes[1, 0].set_title("Discharge Current")
    axes[1, 0].grid(True, linestyle="--", alpha=0.4)

    axes[1, 1].plot(t, trajectory_df["temp_c"], color="#d62728", linewidth=2.0)
    axes[1, 1].set_xlabel("Flight Time (s)")
    axes[1, 1].set_ylabel("Temperature (°C)")
    axes[1, 1].set_title("Battery Temperature")
    axes[1, 1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")

    return fig
