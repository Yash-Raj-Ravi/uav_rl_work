# UAV Battery RL

**Reinforcement Learning-Based Adaptive Battery Management for Endurance Optimization in Autonomous UAVs**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Env-Gymnasium-0081A5)](https://gymnasium.farama.org/)
[![PyTorch](https://img.shields.io/badge/DL-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-4B8BBE)](https://stable-baselines3.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-34%20Passed-2EA44F)](tests/)

An academic Reinforcement Learning (RL) simulation benchmark and interactive analytics suite for adaptive flight-speed control in battery-constrained autonomous Unmanned Aerial Vehicles (UAVs). Agents operate inside a 2D Gymnasium environment (`UAVBatteryEnv`) coupled to a 6S LiPo electro-thermal equivalent-circuit battery model, learning when to sprint for faster mission completion and when to throttle back to preserve remaining charge.

---

## Table of Contents

- [Overview](#overview)
- [Simulation & Battery Architecture](#simulation--battery-architecture)
- [Algorithms & Experimental Protocol](#algorithms--experimental-protocol)
- [Key Experimental Results](#key-experimental-results)
- [Visualizations & Flight Replay](#visualizations--flight-replay)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage & CLI Workflow](#usage--cli-workflow)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [Documentation & Academic Report](#documentation--academic-report)
- [Limitations & Scope](#limitations--scope)

---

## Overview

Autonomous multi-rotor UAVs face an inherent trade-off between mission speed and propulsion power draw: flying faster shortens mission duration and time-dependent penalties, whereas moderate speeds minimize energy consumed per meter traveled ($P(v)/v$) and reduce current-induced voltage sag and Peukert losses.

This project provides:

- **2D Waypoint Navigation Environment (`src/uav_battery_rl/environment/`)**: Sequential 4-waypoint navigation in a $500\text{ m} \times 500\text{ m}$ arena with exact waypoint capture (no overshoot), automatic return-to-home $(0, 0)$, and quadratic-hover propulsion power $P(v) = P_{\text{hover}} + k_v v^2$.
- **Electro-Thermal 6S LiPo Battery Model (`src/uav_battery_rl/battery/`)**: Coulomb-counting State of Charge (SoC), nonlinear Open Circuit Voltage (OCV), Peukert rate correction, 1-RC Thevenin equivalent circuit, lumped thermal dynamics, temperature-dependent capacity, and cumulative degradation stress—each toggleable via `configs/battery.yaml`.
- **Three RL Agents & Two Analytical Baselines (`src/uav_battery_rl/algorithms/`, `baselines/`)**: Tabular Q-Learning (custom state discretization), Deep Q-Network (DQN), Proximal Policy Optimization (PPO), Fixed-Speed ($15\text{ m/s}$), and Energy-Efficient ($\min_v P(v)/v \rightarrow 10\text{ m/s}$).
- **Scenario-Paired Statistical Pipeline (`src/uav_battery_rl/evaluation/`, `visualization/`)**: Reproducible 30-scenario evaluation (`seeds 1000–1029`) across 3 independent RL training seeds (`0, 1, 2`), explicitly separating physically infeasible scenarios from algorithm failures and applying normality-gated paired tests with compatible confidence intervals and Holm-Bonferroni corrections.
- **Interactive Streamlit Dashboard (`app/app.py`)**: Live episode simulation, 2D trajectory replay, battery SoC/voltage/current/temperature telemetry plots, and side-by-side RL vs. baseline comparison.

---

## Simulation & Battery Architecture

| Subsystem | Key Parameters & Configuration (`configs/`) |
| :--- | :--- |
| **Arena & Navigation** (`environment.yaml`) | $500.0\text{ m} \times 500.0\text{ m}$ 2D arena, Home $(0, 0)$, 4 waypoints + return-to-home, $\Delta t = 5.0\text{ s}$, max $200$ steps |
| **Action Space** (`environment.yaml`) | `Discrete(3)` flight speeds: `{0: 5.0 m/s, 1: 10.0 m/s, 2: 15.0 m/s}` |
| **Propulsion Power** (`environment.yaml`) | $P(v) = P_{\text{hover}} + k_v v^2$ with $P_{\text{hover}} = 100.0\text{ W}$, $k_v = 0.8$ ($120\text{ W}$, $180\text{ W}$, $280\text{ W}$ at $5, 10, 15\text{ m/s}$) |
| **Scenario Variation** (`environment.yaml`) | `varied` mode: initial SoC in `[0.12, 1.00]` (`low_soc_focus_prob: 0.45` below `0.25`), layout modes `["short", "random", "long"]` |
| **6S LiPo Battery** (`battery.yaml`) | $6$ cells, $5.0\text{ Ah}$ nominal capacity, $18.0\text{ V}$ cutoff voltage, $25.0^\circ\text{C}$ ambient temperature |
| **Electrical & Thermal** (`battery.yaml`) | Peukert $k = 1.15$ ($I_{\text{ref}} = 5.0\text{ A}$), $R_0 = 0.03\ \Omega$, $R_1 = 0.015\ \Omega$, $C_1 = 2000.0\text{ F}$, $C_{\text{th}} = 300.0\text{ J}/^\circ\text{C}$, $G_{\text{th}} = 2.0\text{ W}/^\circ\text{C}$, $\alpha_T = 0.005$ ($T_{\text{ref}} = 20.0^\circ\text{C}$) |
| **Reward Shaping** (`reward.yaml`) | $\gamma = 0.99$, progress weight `10.0`, waypoint bonus `+10.0`, goal completion `+50.0`, energy weight `1.5`, time weight `0.05`, depletion penalty `-50.0`, temp penalty `0.5` above $45.0^\circ\text{C}$ |

---

## Algorithms & Experimental Protocol

All RL models are trained across **3 independent random seeds (`0, 1, 2`)** and evaluated alongside both baselines on **30 identical held-out evaluation scenarios (`1000–1029`)** (`configs/experiment.yaml`).

| Policy | Type | Configuration Highlights (`configs/algorithms/`) |
| :--- | :--- | :--- |
| `fixed_speed` | Analytical Baseline | Constant `15.0 m/s` (`action 2`, fastest speed) |
| `energy_efficient` | Analytical Baseline | Constant `10.0 m/s` (`action 1`, minimizes $P(v)/v = 18.0\text{ J/m}$) |
| `q_learning` | Tabular RL | Non-uniform 7D state discretization (`[6, 5, 4, 3, 5, 5, 5]` bin edges), `3,500` training episodes |
| `dqn` | Deep RL (SB3) | `[64, 64]` MLP policy, replay buffer `20,000`, `80,000` timesteps |
| `ppo` | Actor-Critic RL (SB3) | `[64, 64]` MLP policy, `n_steps = 512`, `n_epochs = 5`, `80,000` timesteps |

### Statistical Analysis Methodology (Exploratory)

- **Scenario-Paired Aggregation ($N = 30$):** RL metrics across the $K = 3$ trained models are first averaged per `eval_seed` (`1000–1029`) before computing scenario standard deviations and Student-$t$ 95% confidence intervals, preventing pseudoreplication. Training-seed variation ($K = 3$) is reported separately via `*_seed_std` and `training_seed_summary.csv`.
- **Feasibility vs. Policy Failure Separation:** Evaluation seed `1002` is physically infeasible even at the energy-optimal $10\text{ m/s}$ profile and is recorded in `infeasible_scenarios.csv` rather than silently filtered out or misattributed as an RL failure.
- **Hypothesis Testing & Compatible CIs:** Paired differences on matched scenarios (`episode_reward` across $N = 30$; energy and duration on matched feasible successful scenarios) use Shapiro-Wilk normality gating ($p \ge 0.05, n \ge 5$) to choose between paired $t$-tests (with Student-$t$ CIs) and Wilcoxon signed-rank tests (with Hodges-Lehmann pseudomedian shift estimates and tie-adjusted Walsh 95% CIs). Mission completion uses an exact scenario-clustered sign-flip permutation test paired with a scenario-cluster bootstrap 95% CI, preserving all $K = 3$ outcomes per scenario. Holm-Bonferroni adjustment is applied across the 6 comparisons per metric family.

---

## Key Experimental Results

### 1. Overall Evaluation Summary (`outputs/results/algorithm_comparison.csv`)

Metrics span all $30$ scenarios (`1000–1029`, $29$ feasible + $1$ physically infeasible scenario at `seed 1002`; $90$ total RL rollouts per algorithm across $K=3$ seeds).

| Policy | All Completion (%) | Feasible Completion (%) | Alg Failures / Infeasible | Total Energy (Wh) | Duration (s) | Final SoC | Reward (Mean $\pm$ 95% CI) | Seed Std (Reward) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_speed` (15 m/s) | 90.00% | 93.10% | 2 / 1 | 9.79 | 125.8 | 0.2009 | $82.94 \pm 11.41$ | — |
| `energy_efficient` (10 m/s) | 96.67% | 100.00% | 0 / 1 | 9.28 | 185.5 | 0.2146 | $87.90 \pm 6.73$ | — |
| `q_learning` | **96.67%** | **100.00%** | **0** / 3 | 9.75 | 139.9 | 0.2030 | **$89.36 \pm 6.77$** | **0.14** |
| `dqn` | 94.44% | 97.70% | 2 / 3 | 9.81 | 164.7 | 0.2050 | $85.73 \pm 7.56$ | 3.14 |
| `ppo` | 93.33% | 96.55% | 3 / 3 | 9.89 | 145.7 | 0.2014 | $85.26 \pm 8.37$ | 3.13 |

### 2. Successfully Completed Feasible Missions (`outputs/results/successful_mission_summary.csv`)

Computed strictly over physically feasible missions completed without depletion or timeout.

| Policy | Successful Runs | Unique Scenarios | Energy (Mean $\pm$ SD, Wh) | Duration (Mean $\pm$ SD, s) | Final SoC (Mean) | Max Temp (Mean, $^\circ\text{C}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_speed` | 27 / 29 | 27 | $9.26 \pm 4.13$ | $119.1 \pm 53.2$ | 0.2220 | 26.44 |
| `energy_efficient` | 29 / 29 | 29 | $9.11 \pm 4.14$ | $182.2 \pm 82.8$ | 0.2217 | 25.75 |
| `q_learning` | **87 / 87** | **29** | $9.62 \pm 4.27$ | $137.6 \pm 58.4$ | 0.2097 | 26.33 |
| `dqn` | 85 / 87 | 29 | $9.67 \pm 4.53$ | $164.3 \pm 87.6$ | 0.2122 | 26.12 |
| `ppo` | 84 / 87 | 29 | $9.78 \pm 4.29$ | $145.1 \pm 59.3$ | 0.2083 | 26.30 |

### 3. Speed Adaptation Behavior (`outputs/results/behavior_analysis.csv`)

| Policy | Overall Mean Speed (m/s) | Low SoC ($<25\%$) Mean Speed | High SoC ($\ge 50\%$) Mean Speed | Action Share (`5 / 10 / 15 m/s`) |
| :--- | :---: | :---: | :---: | :---: |
| `fixed_speed` | 15.00 | 15.00 | 15.00 | 0.0% / 0.0% / 100.0% |
| `energy_efficient` | 10.00 | 10.00 | 10.00 | 0.0% / 100.0% / 0.0% |
| `q_learning` | 13.44 | 13.11 | 14.31 | 5.0% / 21.2% / 73.8% |
| `dqn` | 11.38 | 11.20 | 11.96 | 16.9% / 38.5% / 44.6% |
| `ppo` | 12.90 | 12.29 | 14.59 | 16.5% / 9.1% / 74.4% |

### 4. Exploratory Paired Comparison Highlights (`outputs/results/paired_policy_comparisons.csv`)

- **`q_learning` vs. `energy_efficient` (Reward, $N=30$):** Mean paired difference $+1.462$ (`paired_t`, 95% Student-$t$ CI $[+1.026, +1.898]$, $p_{\text{Holm}} = 9.30 \times 10^{-7}$), while finishing **$-43.33\text{ s}$** faster (`wilcoxon` Hodges-Lehmann shift, Walsh 95% CI $[-54.17, -32.50]\text{ s}$, $p_{\text{Holm}} = 1.27 \times 10^{-5}$) and maintaining $100\%$ feasible completion (`29/29` per seed).
- **`RL` vs. `fixed_speed` (Reward, $N=30$):** On easy high-SoC missions `fixed_speed` finishes fastest (`HL = -0.37` for Q-Learning, `-1.11` for DQN, `-0.94` for PPO via Wilcoxon), whereas large `+95`-point gains when `fixed_speed` depletes on edge-case feasible scenarios (`seeds 1006, 1014`) yield positive raw mean differences (`+6.42`, `+2.79`, `+2.32`).
- **Mission Completion ($N=30$):** Exact scenario-clustered sign-flip permutation tests yield $p_{\text{Holm}} = 1.000$ across all 6 policy pairs because only 2 scenarios show completion differences across policies.

---

## Visualizations & Flight Replay

All figures below are generated directly from evaluated policies by `python scripts/generate_results.py`.

### Algorithm Performance & Paired Statistical Comparisons

![Algorithm Comparison](outputs/figures/algorithm_comparison.png)

![Successful Mission Comparison](outputs/figures/successful_mission_comparison.png)

![Paired Policy Comparison](outputs/figures/paired_policy_comparison.png)

### Training Dynamics & SoC-Conditioned Speed Adaptation

![Training Curves](outputs/figures/training_curves.png)

![Speed Proportions vs SoC](outputs/figures/speed_proportions_vs_soc.png)

<details>
<summary><strong>Click to expand additional trajectory, telemetry, and flight replay figures (Seed 1000)</strong></summary>

#### Common Mission Route & Speed Profile (Seed 1000)

![Common Mission Route](outputs/figures/common_mission_route_seed1000.png)

![Speed vs Distance](outputs/figures/speed_vs_distance_seed1000.png)

#### Tabular Q-Learning Battery Telemetry & Animated Replay (Seed 1000)

![Tabular Q-Learning Battery Telemetry](outputs/figures/tabular_q_learning_battery_telemetry_seed1000.png)

![Tabular Q-Learning Flight Replay](outputs/figures/tabular_q_learning_replay_seed1000.gif)

</details>

---

## Repository Structure

```text
uav_rl/
├── .streamlit/                 # Streamlit theme configuration (config.toml)
├── app/                        # Interactive Streamlit dashboard
│   ├── app.py                  # Main Streamlit entrypoint
│   ├── assets/                 # Dashboard static assets
│   └── components/             # Modular UI & plotting panels
├── configs/                    # YAML configuration files
│   ├── algorithms/             # q_learning.yaml, dqn.yaml, ppo.yaml
│   ├── battery.yaml            # 6S LiPo electro-thermal & feature switches
│   ├── environment.yaml        # Arena, power model & scenario variation
│   ├── experiment.yaml         # Multi-seed & evaluation protocol settings
│   └── reward.yaml             # MDP reward weights & discount factor
├── docs/                       # Architecture, battery, MDP & protocol specs
├── notebooks/                  # Exploratory analysis notebooks
├── outputs/
│   ├── figures/                # Generated evaluation PNGs & replay GIFs
│   ├── logs/                   # Training CSV logs & resolved YAML snapshots
│   ├── models/                 # Trained Q-learning (.npz) & DQN/PPO (.zip) checkpoints
│   ├── results/                # Aggregated statistical & comparison CSVs
│   └── trajectories/           # Per-step rollout trajectories
├── report/                     # LaTeX academic report (main.tex, references.bib, sections/)
├── scripts/                    # Experiment orchestration scripts
│   ├── run_baselines.py        # Evaluate Fixed-Speed & Energy-Efficient baselines
│   ├── run_all_experiments.py  # Multi-seed RL training runner (seeds 0, 1, 2)
│   ├── evaluate_all.py         # Full cross-policy statistical evaluation
│   └── generate_results.py     # Generate CSV summaries, figures & GIFs
├── src/uav_battery_rl/         # Core installable Python package
│   ├── algorithms/             # Tabular Q-Learning, DQN, PPO wrappers
│   ├── baselines/              # Fixed-Speed & Energy-Efficient policies
│   ├── battery/                # Electro-thermal 6S LiPo simulation engine
│   ├── environment/            # UAVBatteryEnv (Gymnasium) & kinematics
│   ├── evaluation/             # Scenario-paired stats, tests & CIs
│   ├── training/               # CLI training entrypoints per algorithm
│   ├── utils/                  # Config loaders, seeding & helpers
│   └── visualization/          # Matplotlib plots & animation generators
├── tests/
│   ├── unit/                   # Battery, navigation, reward & exception unit tests
│   └── integration/            # Gymnasium check_env & RL rollout tests
├── pyproject.toml              # Package metadata & build configuration
└── requirements.txt            # Runtime & dashboard dependencies
```

---

## Installation

1. **Create and activate a Python 3.11+ virtual environment:**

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

## Usage & CLI Workflow

### 1. Automated Testing

```powershell
python -m pytest -v
```

Runs all `34` unit and integration tests (`tests/unit/`, `tests/integration/`), verifying battery physics, exceptions, 2D navigation, reward shaping, Gymnasium `check_env`, statistical aggregation/tests, and Q-Learning/DQN/PPO interfaces.

### 2. Run Analytical Baselines

```powershell
python scripts/run_baselines.py
```

Evaluates Fixed-Speed (`15 m/s`) and Energy-Efficient (`10 m/s`) baselines over evaluation seeds `1000–1029`, saving CSV results to `outputs/results/` and sample trajectories to `outputs/trajectories/`.

### 3. Train RL Agents

**Smoke tests (fast verification):**

```powershell
python -m uav_battery_rl.training.train_q_learning --seed 0 --smoke-test
python -m uav_battery_rl.training.train_dqn --seed 0 --smoke-test
python -m uav_battery_rl.training.train_ppo --seed 0 --smoke-test
```

**Full single-seed training (`configs/algorithms/*.yaml` budgets):**

```powershell
python -m uav_battery_rl.training.train_q_learning --seed 0
python -m uav_battery_rl.training.train_dqn --seed 0
python -m uav_battery_rl.training.train_ppo --seed 0
```

**Full multi-seed experiments (seeds `0, 1, 2`):**

```powershell
python scripts/run_all_experiments.py
```

Saves trained checkpoints to `outputs/models/{q_learning,dqn,ppo}/` (`.npz` for Q-Learning, `.zip` for DQN/PPO) and training logs plus resolved config snapshots to `outputs/logs/`.

### 4. Evaluate All Policies & Statistical Comparison

```powershell
python scripts/evaluate_all.py
```

Evaluates both baselines and all trained RL checkpoints over seeds `1000–1029`, writing:

- `outputs/results/all_episodes_eval.csv` & `outputs/results/all_steps_eval.csv`
- `outputs/results/algorithm_comparison.csv`
- `outputs/results/successful_mission_summary.csv`
- `outputs/results/paired_policy_comparisons.csv`
- `outputs/results/training_seed_summary.csv`
- `outputs/results/behavior_analysis.csv`
- `outputs/results/infeasible_scenarios.csv`

### 5. Generate Figures & Animations

```powershell
python scripts/generate_results.py
```

*(Append `--include-smoke` when generating plots from smoke-test checkpoints.)*

Writes all comparison PNGs, training curves, speed-vs-SoC plots, battery telemetry charts, and animated flight replay GIFs to `outputs/figures/` along with episode trajectories in `outputs/trajectories/`.

### 6. Launch Interactive Streamlit Dashboard

```powershell
streamlit run app/app.py
```

Launches the web UI for running/replaying single UAV episodes, inspecting SoC/voltage/current/temperature telemetry, and comparing trained RL checkpoints against baselines on identical seeds.

---

## Deploy on Streamlit Community Cloud

This project includes the dashboard entrypoint at `app/app.py`. The root `requirements.txt` lists the runtime dependencies, and `.streamlit/config.toml` sets the dashboard theme. The deployment ignore rules include the nine full trained checkpoints while leaving smoke-test checkpoints out; the full models are only a few megabytes total.

1. Push this repository to a GitHub repository you control, including `app/`, `configs/`, `src/`, `outputs/models/`, `requirements.txt`, and `.streamlit/config.toml`.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and choose **Create app**.
3. Select the GitHub repository and branch, then set the app file path to `app/app.py`.
4. Choose **Python 3.11** in **Advanced settings**, matching the project's declared Python requirement.
5. Deploy. No secrets are required by this dashboard.

For local deployment checks, install `requirements.txt` and run `streamlit run app/app.py` from the repository root. Community Cloud runs on Linux and has finite CPU and memory; the app loads small CPU inference checkpoints and runs one simulation (plus an optional baseline) when requested. Training is not part of the hosted workflow.

---

## Documentation & Academic Report

Detailed technical specifications and manuscript source files are maintained alongside the codebase:

- [`docs/architecture.md`](docs/architecture.md) — System & module design
- [`docs/battery_model.md`](docs/battery_model.md) — 6S LiPo electro-thermal equations & parameter reference
- [`docs/mdp_specification.md`](docs/mdp_specification.md) — Observation space, action space, and transitions
- [`docs/reward_design.md`](docs/reward_design.md) — Reward formulation and shaping analysis
- [`docs/experiment_protocol.md`](docs/experiment_protocol.md) — Training, seeding, and evaluation protocol
- [`report/main.tex`](report/main.tex) — Full LaTeX academic report & bibliography ([`report/references.bib`](report/references.bib))

---

## Limitations & Scope

- **Exploratory Sample Sizes:** Evaluation compares $N = 30$ held-out scenarios across $K = 3$ training seeds per RL algorithm. Scenario-level paired tests and 95% CIs are conditional on these $K = 3$ checkpoints and do not establish generalization across arbitrary training seeds.
- **Thermal Regime:** Under the configured 4-waypoint arena missions (`max_temp_peak_c` $\approx 27.4^\circ\text{C}$), battery temperature remains well below the $45.0^\circ\text{C}$ penalty threshold; low-SoC capacity and voltage cutoff dynamics dominate speed-adaptation pressure.
- **2D Kinematic Idealization:** The simulator models planar point-mass UAV kinematics without wind disturbances, obstacle avoidance, or 3D climb/descent aerodynamics.
