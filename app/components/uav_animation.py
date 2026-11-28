"""2D UAV trajectory, waypoint status, and interactive step-replay UI component."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from uav_battery_rl.visualization.animate_uav import render_trajectory_frame


def render_uav_map_panel(
    trajectory_df: pd.DataFrame,
    mission_meta: dict[str, Any],
    arena_width_m: float,
    arena_height_m: float,
    title: str = "2D UAV Navigation & Waypoint Map",
) -> int:
    """Render the interactive 2D UAV map with a replay step slider and return selected step."""
    st.subheader(title)
    max_idx = max(0, len(trajectory_df) - 1)
    if "uav_replay_step" in st.session_state:
        st.session_state["uav_replay_step"] = min(max(int(st.session_state["uav_replay_step"]), 0), max_idx)
    step_idx = st.slider(
        "Replay Timestep",
        min_value=0,
        max_value=max_idx,
        value=max_idx,
        step=1,
        key="uav_replay_step",
    )

    row = trajectory_df.iloc[step_idx]
    target_label = (
        "Home (0, 0)"
        if bool(row["returning_home"])
        else f"Waypoint {int(row['waypoints_completed']) + 1}"
    )
    st.caption(
        f"Active Target: **{target_label}** | "
        f"Position: `({row['x_m']:.1f} m, {row['y_m']:.1f} m)` | "
        f"Waypoints Completed: **{int(row['waypoints_completed'])} / 4**"
    )

    fig = render_trajectory_frame(
        trajectory_df=trajectory_df,
        home=mission_meta["home"],
        waypoints=mission_meta["waypoints"],
        frame_idx=step_idx,
        arena_width_m=arena_width_m,
        arena_height_m=arena_height_m,
        title=title,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    return step_idx
