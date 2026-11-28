"""Battery telemetry dashboard component (SoC, voltage, current, temp, energy, stress)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from uav_battery_rl.visualization.battery_plots import plot_battery_telemetry


def render_battery_dashboard(
    trajectory_df: pd.DataFrame,
    step_idx: int,
    cutoff_voltage_v: float = 18.0,
    max_safe_temp_c: float = 60.0,
) -> None:
    """Display live-replay battery metrics, safety status, and telemetry curves."""
    st.subheader("Battery Telemetry Dashboard")
    row = trajectory_df.iloc[max(0, min(step_idx, len(trajectory_df) - 1))]

    soc_pct = float(row["soc"]) * 100.0
    voltage = float(row["voltage_v"])
    current = float(row["current_a"])
    temp_c = float(row["temp_c"])
    energy_wh = float(row["total_energy_wh"])
    stress = float(row["stress"])

    c1, c2, c3 = st.columns(3)
    c1.metric("State of Charge", f"{soc_pct:.1f}%")
    c2.metric("Terminal Voltage", f"{voltage:.2f} V")
    c3.metric("Discharge Current", f"{current:.2f} A")

    c4, c5, c6 = st.columns(3)
    c4.metric("Temperature", f"{temp_c:.2f} °C")
    c5.metric("Cumulative Energy", f"{energy_wh:.2f} Wh")
    c6.metric("Degradation Stress", f"{stress:.2f}")

    st.progress(min(max(float(row["soc"]), 0.0), 1.0), text=f"Remaining Battery SoC: {soc_pct:.1f}%")

    if voltage <= cutoff_voltage_v or soc_pct <= 5.0:
        st.error(f"Critical battery state: Voltage={voltage:.2f} V, SoC={soc_pct:.1f}%")
    elif temp_c >= max_safe_temp_c:
        st.warning(f"High battery temperature warning: {temp_c:.1f} °C >= {max_safe_temp_c:.1f} °C")
    else:
        st.success("Battery operating within nominal voltage and thermal limits.")

    sub_df = trajectory_df.iloc[: step_idx + 1]
    fig = plot_battery_telemetry(sub_df, title="Battery Electro-Thermal Telemetry")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
