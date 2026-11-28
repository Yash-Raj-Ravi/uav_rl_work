"""Modular UI components for the Streamlit UAV Battery RL dashboard."""

from app.components.battery_dashboard import render_battery_dashboard
from app.components.metrics_panel import render_comparison_panel, render_performance_panel
from app.components.uav_animation import render_uav_map_panel

__all__ = [
    "render_battery_dashboard",
    "render_comparison_panel",
    "render_performance_panel",
    "render_uav_map_panel",
]
