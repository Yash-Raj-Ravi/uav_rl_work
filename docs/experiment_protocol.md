# Experiment Protocol

Configured in [`configs/experiment.yaml`](file:///c:/Users/Yash%20Raj/Desktop/uav_rl/configs/experiment.yaml) and algorithm YAMLs under `configs/algorithms/`.

## Training Protocol

- **Training Seeds:** `[0, 1, 2]`
- **Scenario Modes (`configs/environment.yaml`):**
  - `varied`: Reproducibly samples `initial_soc` (with `low_soc_focus_prob = 0.45` on `[0.12, 0.25]` and `0.55` on `[0.25, 1.00]`) and waypoint layout scale (`short`, `random`, `long` inside $500\text{ m} \times 500\text{ m}$), explicitly reporting `scenario_feasible` without silently altering infeasible scenarios.
  - `default`: Original fixed-SoC ($1.0$) random benchmark preserved for baseline comparison.
- **Initial Training Budgets:**
  - Tabular Q-Learning: `3,500` episodes (non-uniform bins `[6, 5, 4, 3, 5, 5, 5]` via `custom_bin_edges`)
  - DQN: `80,000` timesteps (`[64, 64]` MLP, replay buffer `20,000`)
  - PPO: `80,000` timesteps (`[64, 64]` MLP, `n_steps = 512`, `batch_size = 64`)
- **Smoke-Test Budgets:** Supported via `--smoke-test` (`50` episodes for Q-learning; `1,000`–`1,024` timesteps for DQN/PPO).

## Evaluation Protocol

- **Evaluation Seeds:** `1000` through `1029` (30 identical waypoint layouts).
- **Policies Evaluated:**
  1. `FixedSpeedBaseline` (15 m/s)
  2. `EnergyEfficientBaseline` (minimum $P(v)/v$, 10 m/s under default parameters)
  3. `TabularQLearningAgent`
  4. `DQNAgent`
  5. `PPOAgent`
- **Reported Metrics:** Mission completion rate (overall, feasible-only, low-SoC vs. high-SoC), failed mission count, total energy (Wh), flight duration (s), final SoC, maximum battery temperature (°C), mean episode reward, and policy behavior breakdown (`behavior_analysis.csv`: action counts, mean speed, SoC/distance-conditioned action distributions, and energy by speed).
- **Fairness Rule:** All policies are evaluated under identical `environment.yaml`, `battery.yaml`, and `reward.yaml` configurations, and policies are compared multi-dimensionally rather than ranking solely by reward.
