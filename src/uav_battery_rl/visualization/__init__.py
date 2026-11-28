"""Plotting and animation utilities for trajectories, battery states, and training."""

from uav_battery_rl.visualization.animate_uav import animate_uav_trajectory, render_trajectory_frame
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

__all__ = [
    "animate_uav_trajectory",
    "plot_action_proportions_vs_soc",
    "plot_algorithm_comparison",
    "plot_battery_telemetry",
    "plot_current_vs_time",
    "plot_paired_policy_comparison",
    "plot_soc_vs_time",
    "plot_speed_vs_cumulative_distance",
    "plot_speed_vs_soc",
    "plot_successful_mission_comparison",
    "plot_temperature_vs_time",
    "plot_training_curves",
    "plot_trajectory",
    "plot_trajectory_comparison",
    "plot_voltage_vs_time",
    "render_trajectory_frame",
]
