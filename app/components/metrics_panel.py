"""Performance analysis and RL-vs-baseline comparison panels."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from uav_battery_rl.visualization.trajectory import plot_trajectory_comparison


def render_performance_panel(
    summary: dict[str, Any],
    trajectory_df: pd.DataFrame,
    step_idx: int,
) -> None:
    """Display mission performance metrics and selected UAV speed."""
    st.subheader("Mission Performance Analysis")
    row = trajectory_df.iloc[max(0, min(step_idx, len(trajectory_df) - 1))]

    status_text = "Mission Success" if summary["mission_success"] else f"Failed ({summary['termination_reason']})"

    m1, m2, m3 = st.columns(3)
    m1.metric("Selected Speed (at Step)", f"{float(row['speed_mps']):.0f} m/s")
    m2.metric("Mission Duration", f"{summary['flight_duration_s']:.0f} s")
    m3.metric("Total Energy Consumed", f"{summary['total_energy_wh']:.2f} Wh")

    m4, m5, m6 = st.columns(3)
    m4.metric("Final SoC", f"{summary['final_soc'] * 100.0:.1f}%")
    m5.metric("Waypoints Completed", f"{summary['waypoints_completed']} / 4")
    m6.metric("Episode Reward", f"{summary['episode_reward']:.2f}")

    if summary["mission_success"]:
        st.success(f"Outcome: {status_text}")
    else:
        st.error(f"Outcome: {status_text}")

    with st.expander("Step-by-Step Speed & Telemetry Log"):
        st.dataframe(trajectory_df, use_container_width=True, height=260)


def render_comparison_panel(
    primary_label: str,
    primary_summary: dict[str, Any],
    primary_traj: pd.DataFrame,
    baseline_label: str,
    baseline_summary: dict[str, Any],
    baseline_traj: pd.DataFrame,
    mission_meta: dict[str, Any],
    arena_width_m: float,
    arena_height_m: float,
) -> None:
    """Display overlaid trajectories and side-by-side comparison table."""
    st.subheader(f"Comparison Mode: {primary_label} vs. {baseline_label}")

    col_plot, col_table = st.columns([1.2, 1.0])

    with col_plot:
        fig = plot_trajectory_comparison(
            {
                primary_label: primary_traj,
                baseline_label: baseline_traj,
            },
            home=mission_meta["home"],
            waypoints=mission_meta["waypoints"],
            title="Same-Seed Trajectory Comparison",
            arena_width_m=arena_width_m,
            arena_height_m=arena_height_m,
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_table:
        comp_df = pd.DataFrame(
            [
                {
                    "Policy": primary_label,
                    "Success": primary_summary["mission_success"],
                    "Waypoints": f"{primary_summary['waypoints_completed']}/4",
                    "Energy (Wh)": round(primary_summary["total_energy_wh"], 3),
                    "Duration (s)": round(primary_summary["flight_duration_s"], 1),
                    "Final SoC (%)": round(primary_summary["final_soc"] * 100.0, 2),
                    "Max Temp (°C)": round(primary_summary["max_temp_c"], 2),
                    "Reward": round(primary_summary["episode_reward"], 2),
                },
                {
                    "Policy": baseline_label,
                    "Success": baseline_summary["mission_success"],
                    "Waypoints": f"{baseline_summary['waypoints_completed']}/4",
                    "Energy (Wh)": round(baseline_summary["total_energy_wh"], 3),
                    "Duration (s)": round(baseline_summary["flight_duration_s"], 1),
                    "Final SoC (%)": round(baseline_summary["final_soc"] * 100.0, 2),
                    "Max Temp (°C)": round(baseline_summary["max_temp_c"], 2),
                    "Reward": round(baseline_summary["episode_reward"], 2),
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        energy_diff = primary_summary["total_energy_wh"] - baseline_summary["total_energy_wh"]
        time_diff = primary_summary["flight_duration_s"] - baseline_summary["flight_duration_s"]
        st.info(
            f"Delta ({primary_label} − {baseline_label}): "
            f"Energy = `{energy_diff:+.3f} Wh`, Duration = `{time_diff:+.1f} s`."
        )
