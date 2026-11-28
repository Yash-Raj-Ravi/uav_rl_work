# System Architecture

## Overview

`uav_battery_rl` follows a modular `src/` package layout designed to separate physics simulation, MDP environment logic, reinforcement learning algorithms, evaluation, visualization, and interactive demonstration.

## Package Structure

- `uav_battery_rl.battery`: Implements `BatteryModel`, `BatteryConfig`, and explicit physical exceptions (`InfeasiblePowerError`, `BatteryDepletedError`). Handles electro-thermal dynamics independently of UAV kinematics.
- `uav_battery_rl.environment`:
  - `power_model.py`: Computes speed-dependent UAV power $P(v) = P_{\text{hover}} + k_v v^2$ and step energy consumption.
  - `navigation.py`: Manages 2D kinematics, reproducible 4-waypoint generation, exact stopping without overshoot, and automatic return-to-home switching.
  - `reward.py`: Computes configurable, progress-based step rewards without penalizing target transitions.
  - `uav_env.py`: `UAVBatteryEnv`, a Gymnasium-compatible environment coupling navigation, power, battery, and reward.
- `uav_battery_rl.baselines`: Rule-based policies (`FixedSpeedBaseline`, `EnergyEfficientBaseline`) exposing a unified `predict(obs, deterministic=True)` interface.
- `uav_battery_rl.algorithms`:
  - `q_learning.py`: Custom `TabularQLearningAgent` with 7D uniform discretization and `.npz` persistence (storing Q-table, bin edges, and config).
  - `dqn.py` / `ppo.py` / `networks.py`: Wrappers around Stable-Baselines3 `DQN` and `PPO` with compact MLP architectures (`[64, 64]`).
- `uav_battery_rl.training`: Reproducible single-seed and CLI training pipelines (`train_q_learning.py`, `train_dqn.py`, `train_ppo.py`) saving models, config snapshots, and episode CSV logs.
- `uav_battery_rl.evaluation`: Unified single-episode runner, metrics aggregation across training seeds, and cross-algorithm comparison outputting CSV tables.
- `uav_battery_rl.visualization`: Matplotlib plots for 2D trajectories, battery telemetry, training reward curves, comparison bar charts, and GIF flight replays.
- `uav_battery_rl.utils`: YAML config loading/merging, deterministic global seeding, and logging setup.
- `app/`: Streamlit interactive dashboard with modular components (`uav_animation.py`, `battery_dashboard.py`, `metrics_panel.py`).
