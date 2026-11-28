"""Streamlit Interactive Dashboard for UAV Battery Management RL."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

# Ensure src/ is importable even if launched directly without editable install
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.components.battery_dashboard import render_battery_dashboard
from app.components.metrics_panel import render_comparison_panel, render_performance_panel
from app.components.uav_animation import render_uav_map_panel
from uav_battery_rl.environment.uav_env import UAVBatteryEnv
from uav_battery_rl.evaluation.compare_algorithms import discover_trained_models
from uav_battery_rl.evaluation.evaluator import load_policy, run_episode
from uav_battery_rl.utils.config_loader import load_config


ALGO_LABELS = {
    "Q-Learning": "q_learning",
    "DQN": "dqn",
    "PPO": "ppo",
    "Baseline: Fixed Speed (15 m/s)": "fixed_speed",
    "Baseline: Energy-Efficient": "energy_efficient",
}

TRAIN_COMMANDS = {
    "q_learning": "python -m uav_battery_rl.training.train_q_learning --seed 0",
    "dqn": "python -m uav_battery_rl.training.train_dqn --seed 0",
    "ppo": "python -m uav_battery_rl.training.train_ppo --seed 0",
}


def main() -> None:
    st.set_page_config(
        page_title="UAV Battery RL Dashboard",
        page_icon="🛸",
        layout="wide",
    )

    st.title("Adaptive UAV Battery Management & Navigation RL")
    st.caption(
        "Reinforcement Learning-Based Adaptive Battery Management for Endurance Optimization "
        "in Autonomous UAVs"
    )

    config = load_config(config_dir=PROJECT_ROOT / "configs")
    models_dir = PROJECT_ROOT / config["experiment"]["output_dir"] / "models"
    discovered = discover_trained_models(models_dir, include_smoke=True)

    # --- Sidebar: RL Controls ---
    st.sidebar.header("Simulation & RL Controls")

    selected_label = st.sidebar.selectbox(
        "Select Policy / Algorithm",
        options=list(ALGO_LABELS.keys()),
        index=2,
    )
    policy_key = ALGO_LABELS[selected_label]

    selected_model_path: Path | None = None
    if policy_key in ("q_learning", "dqn", "ppo"):
        checkpoints = discovered.get(policy_key, [])
        if checkpoints:
            ckpt_options = {p.name: p for _, p in checkpoints}
            chosen_name = st.sidebar.selectbox(
                "Trained Model Checkpoint",
                options=list(ckpt_options.keys()),
            )
            selected_model_path = ckpt_options[chosen_name]
        else:
            st.sidebar.warning(f"No trained models found for `{policy_key}`.")
            st.sidebar.code(TRAIN_COMMANDS[policy_key], language="bash")

    eval_seed = int(
        st.sidebar.number_input(
            "Evaluation Seed",
            min_value=0,
            max_value=100000,
            value=1000,
            step=1,
        )
    )

    compare_enabled = st.sidebar.checkbox("Enable Comparison vs. Baseline", value=True)
    baseline_choice = st.sidebar.selectbox(
        "Comparison Baseline",
        options=["fixed_speed", "energy_efficient"],
        format_func=lambda k: "Fixed Speed (15 m/s)" if k == "fixed_speed" else "Energy-Efficient (min P/v)",
        disabled=not compare_enabled,
    )

    col_run, col_reset = st.sidebar.columns(2)
    run_clicked = col_run.button("Run Episode", type="primary", use_container_width=True)
    reset_clicked = col_reset.button("Reset", use_container_width=True)

    if reset_clicked:
        st.session_state.pop("sim_result", None)
        st.session_state.pop("uav_replay_step", None)

    if run_clicked:
        st.session_state.pop("uav_replay_step", None)
        if policy_key in ("q_learning", "dqn", "ppo") and selected_model_path is None:
            st.error(
                f"Cannot run `{selected_label}` because no trained model checkpoint was found in "
                f"`{models_dir / policy_key}`. Train a model first or select a Baseline policy."
            )
        else:
            env = UAVBatteryEnv(config=config)
            policy = load_policy(policy_key, model_path=selected_model_path, config=config)
            summary, traj_df, mission_meta = run_episode(env=env, policy=policy, seed=eval_seed)

            comp_data = None
            if compare_enabled:
                base_env = UAVBatteryEnv(config=config)
                base_policy = load_policy(baseline_choice, config=config)
                b_summary, b_traj_df, _ = run_episode(env=base_env, policy=base_policy, seed=eval_seed)
                comp_data = {
                    "baseline_label": (
                        "Fixed Speed (15 m/s)"
                        if baseline_choice == "fixed_speed"
                        else "Energy-Efficient"
                    ),
                    "baseline_summary": b_summary,
                    "baseline_traj": b_traj_df,
                }

            st.session_state["sim_result"] = {
                "policy_label": selected_label,
                "summary": summary,
                "traj_df": traj_df,
                "mission_meta": mission_meta,
                "comparison": comp_data,
            }

    if "sim_result" not in st.session_state:
        st.info(
            "Select an algorithm or baseline in the sidebar and click **Run Episode** to simulate "
            "a 4-waypoint + return-home UAV mission."
        )
        if not any(discovered.values()):
            st.markdown(
                "### Quick Start: Train Models\n"
                "No saved RL checkpoints were detected under `outputs/models/`. "
                "You can run baseline policies immediately or train RL agents with:\n"
                "```bash\n"
                "python -m uav_battery_rl.training.train_q_learning --seed 0\n"
                "python -m uav_battery_rl.training.train_dqn --seed 0\n"
                "python -m uav_battery_rl.training.train_ppo --seed 0\n"
                "```"
            )
        return

    res = st.session_state["sim_result"]
    arena_w = float(config["environment"]["arena_width_m"])
    arena_h = float(config["environment"]["arena_height_m"])
    cutoff_v = float(config["battery"]["cutoff_voltage_v"])
    max_temp = float(config["battery"]["max_safe_temp_c"])

    left_col, right_col = st.columns([1.0, 1.15])
    with left_col:
        step_idx = render_uav_map_panel(
            trajectory_df=res["traj_df"],
            mission_meta=res["mission_meta"],
            arena_width_m=arena_w,
            arena_height_m=arena_h,
            title=f"2D UAV Simulation ({res['policy_label']})",
        )
        render_performance_panel(
            summary=res["summary"],
            trajectory_df=res["traj_df"],
            step_idx=step_idx,
        )

    with right_col:
        render_battery_dashboard(
            trajectory_df=res["traj_df"],
            step_idx=step_idx,
            cutoff_voltage_v=cutoff_v,
            max_safe_temp_c=max_temp,
        )

    if res["comparison"] is not None:
        st.divider()
        comp = res["comparison"]
        render_comparison_panel(
            primary_label=res["policy_label"],
            primary_summary=res["summary"],
            primary_traj=res["traj_df"],
            baseline_label=comp["baseline_label"],
            baseline_summary=comp["baseline_summary"],
            baseline_traj=comp["baseline_traj"],
            mission_meta=res["mission_meta"],
            arena_width_m=arena_w,
            arena_height_m=arena_h,
        )


if __name__ == "__main__":
    main()
