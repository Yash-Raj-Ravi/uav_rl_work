# uav_rl_work

## UAV Battery RL

**Reinforcement Learning-Based Adaptive Battery Management for Endurance Optimization in Autonomous UAVs**

## Overview

This project implements a simulated 2D Autonomous Unmanned Aerial Vehicle (UAV) navigation environment (`UAVBatteryEnv`, Gymnasium-compatible) coupled with an electro-thermal 6S LiPo battery model. Reinforcement learning (RL) agents learn discrete flight-speed policies ($5, 10, 15\text{ m/s}$) to visit four randomly generated waypoints sequentially and return safely to home $(0, 0)$ while balancing mission completion, energy consumption, flight time, and battery safety.

### Key Components

- **2D UAV Environment & Power Model** (`src/uav_battery_rl/environment/`): Sequential 4-waypoint navigation without overshoot, automatic return-to-home, and $P(v) = P_{\text{hover}} + k_v v^2$ power model.
- **Advanced 6S LiPo Battery Model** (`src/uav_battery_rl/battery/`): Coulomb-counting SoC, nonlinear OCV, Peukert rate correction, 1-RC Thevenin equivalent circuit, lumped thermal dynamics, temperature-dependent capacity, and cumulative degradation stress with independent feature switches.
- **RL Algorithms & Baselines** (`src/uav_battery_rl/algorithms/`, `baselines/`): Tabular Q-Learning, Stable-Baselines3 DQN, Stable-Baselines3 PPO, Fixed-Speed baseline ($15\text{ m/s}$), and Energy-Efficient baseline ($\min P(v)/v$).
- **Training, Evaluation & Visualization** (`training/`, `evaluation/`, `visualization/`, `scripts/`): YAML-configured training, 30-seed common evaluation (`1000–1029`), academic plots, and GIF flight replays.
- **Interactive Streamlit Frontend** (`app/app.py`): 2D replay map, live battery telemetry dashboard, RL vs. baseline comparison mode.

---

## Installation (Windows / Cross-Platform)

1. **Create and activate a Python 3.11 virtual environment:**

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

   *(Linux/macOS: `source .venv/bin/activate`)*

2. **Install dependencies and editable package:**

   ```powershell
   pip install -r requirements.txt
   pip install -e .
   ```

---

## Execution Commands & Expected Outputs

### 1. Automated Testing

```powershell
python -m pytest -v
```

**Expected output:** Runs all unit tests (`tests/unit/`) and integration tests (`tests/integration/`), verifying battery physics, exceptions, navigation, reward shaping, Gymnasium `check_env`, and Q-Learning/DQN/PPO compatibility.

### 2. Run Baselines

```powershell
python scripts/run_baselines.py
```

**Expected output:** Evaluates Fixed-Speed ($15\text{ m/s}$) and Energy-Efficient ($10\text{ m/s}$) policies over seeds `1000–1029`, writing CSV results to `outputs/results/` and sample trajectories to `outputs/trajectories/`.

### 3. Training RL Agents

**Smoke tests (fast verification):**

```powershell
python -m uav_battery_rl.training.train_q_learning --seed 0 --smoke-test
python -m uav_battery_rl.training.train_dqn --seed 0 --smoke-test
python -m uav_battery_rl.training.train_ppo --seed 0 --smoke-test
```

**Full single-seed training (using `configs/algorithms/*.yaml` budgets):**

```powershell
python -m uav_battery_rl.training.train_q_learning --seed 0
python -m uav_battery_rl.training.train_dqn --seed 0
python -m uav_battery_rl.training.train_ppo --seed 0
```

**Full multi-seed experiments (seeds `0, 1, 2`):**

```powershell
python scripts/run_all_experiments.py
```

**Expected outputs:**
- Trained checkpoints in `outputs/models/{q_learning,dqn,ppo}/` (`.npz` for Q-learning, `.zip` for DQN/PPO).
- Training episode logs (`*_train_log.csv`), resolved config snapshots (`*_config.yaml`), and text logs in `outputs/logs/`.

### 4. Evaluation & Algorithm Comparison

```powershell
python scripts/evaluate_all.py
```

**Expected outputs:** Evaluates all baselines and trained checkpoints on identical evaluation seeds (`1000–1029`), saving per-policy CSVs, `outputs/results/all_episodes_eval.csv`, `outputs/results/algorithm_comparison.csv`, `outputs/results/successful_mission_summary.csv`, `outputs/results/paired_policy_comparisons.csv`, `outputs/results/training_seed_summary.csv`, `outputs/results/behavior_analysis.csv`, `outputs/results/infeasible_scenarios.csv`, and `outputs/results/all_steps_eval.csv`.

#### Statistical Analysis Methodology (Exploratory)

- **Scenario-Paired Aggregation ($N=30$):** For each RL algorithm, runs across the 3 independently trained models (`seeds 0, 1, 2`) are first averaged per evaluation scenario (`eval_seed` `1000–1029`) so that scenario-level standard deviations and Student-$t$ 95% CIs are computed consistently across $N=30$ scenarios without pseudoreplication. Scenario-level inference is strictly conditional on the $K=3$ trained checkpoints and does not establish generalization across arbitrary training seeds ($K=3$ variation is reported separately via `*_seed_std` and `training_seed_summary.csv`).
- **Physical Feasibility & Successful-Only Metrics:** Physically infeasible scenarios (e.g., `seed 1002`) are preserved in `all_episodes_eval.csv` and logged in `infeasible_scenarios.csv`, separate from algorithm failures on feasible scenarios (`algorithm_failures`). `successful_mission_summary.csv` reports energy, duration, final SoC, and max temperature strictly over successfully completed, physically feasible missions.
- **Paired Hypothesis Testing, Compatible CIs & Holm Correction:** Each RL algorithm is compared against both baselines using paired differences on identical scenarios (`episode_reward` across $N=30$; `total_energy_wh` and `flight_duration_s` strictly on matched feasible successful scenarios). Shapiro-Wilk normality checks ($p \ge 0.05$, $n \ge 5$) select between paired $t$-tests (with Student-$t$ mean-difference 95% CIs) and Wilcoxon signed-rank tests (with compatible Hodges-Lehmann location-shift estimates and tie-adjusted Walsh 95% CIs). For `mission_completion`, where RL has $K=3$ outcomes per scenario, McNemar's test on thresholded averages is avoided in favor of an exact scenario-clustered paired sign-flip permutation test on $d_s = \bar{X}_s - Y_s$ paired with a scenario-cluster bootstrap 95% CI. Holm-Bonferroni correction is applied across the 6 comparisons per outcome family. Given $N=30$ scenarios and $K=3$ training seeds, all inferential findings are exploratory.

### 5. Visualizations & Animations

```powershell
python scripts/generate_results.py
```

*(Append `--include-smoke` when generating plots from smoke-test checkpoints.)*

**Expected outputs:** Saves PNG charts (`algorithm_comparison.png`, `successful_mission_comparison.png`, `paired_policy_comparison.png`, `training_curves.png`, `speed_vs_soc_behavior.png`, `speed_proportions_vs_soc.png`, `common_mission_route_seed*.png`, `speed_vs_distance_seed*.png`, `*_battery_telemetry_seed*.png`, individual SoC/voltage/current/temperature plots) and animated flight replay GIFs in `outputs/figures/`, plus episode trajectory CSVs in `outputs/trajectories/`.

### 6. Interactive Streamlit Frontend

```powershell
streamlit run app/app.py
```

**Expected output:** Launches the interactive web dashboard for running/replaying UAV episodes, inspecting battery SoC/voltage/current/temperature telemetry, and comparing trained RL policies against baselines on the same seed.

## Deploy on Streamlit Community Cloud

This project includes the dashboard entrypoint at `app/app.py`. The root `requirements.txt` lists the runtime dependencies, and `.streamlit/config.toml` sets the dashboard theme. The deployment ignore rules include the nine full trained checkpoints while leaving smoke-test checkpoints out; the full models are only a few megabytes total.

1. Push this repository to a GitHub repository you control, including `app/`, `configs/`, `src/`, `outputs/models/`, `requirements.txt`, and `.streamlit/config.toml`.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and choose **Create app**.
3. Select the GitHub repository and branch, then set the app file path to `app/app.py`.
4. Choose Python 3.11 in **Advanced settings**, matching the project's declared Python requirement.
5. Deploy. No secrets are required by this dashboard.

For local deployment checks, install `requirements.txt` and run `streamlit run app/app.py` from the repository root. Community Cloud runs on Linux and has finite CPU and memory; the app loads small CPU inference checkpoints and runs one simulation (plus an optional baseline) when requested. Training is not part of the hosted workflow.
