"""Integration tests for Q-Learning, DQN, PPO, and baseline compatibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from uav_battery_rl.algorithms.dqn import DQNAgent
from uav_battery_rl.algorithms.ppo import PPOAgent
from uav_battery_rl.algorithms.q_learning import TabularQLearningAgent
from uav_battery_rl.baselines.energy_efficient import EnergyEfficientBaseline
from uav_battery_rl.baselines.fixed_speed import FixedSpeedBaseline
from uav_battery_rl.environment.uav_env import UAVBatteryEnv
from uav_battery_rl.evaluation.evaluator import run_episode
from uav_battery_rl.evaluation.metrics import compute_behavior_metrics
from uav_battery_rl.utils.config_loader import load_config


def test_baselines_complete_episode() -> None:
    cfg = load_config()
    env = UAVBatteryEnv(config=cfg)

    for baseline in (
        FixedSpeedBaseline(action=2, action_speeds=env.action_speeds),
        EnergyEfficientBaseline(power_model=env.power_model, action_speeds=env.action_speeds),
    ):
        summary, traj_df, _ = run_episode(env=env, policy=baseline, seed=1000)
        assert summary["mission_success"] is True
        assert summary["waypoints_completed"] == 4
        assert len(traj_df) > 1


def test_q_learning_train_save_load_predict(tmp_path: Path) -> None:
    cfg = load_config(algorithm="q_learning")
    env = UAVBatteryEnv(config=cfg)
    agent = TabularQLearningAgent(num_actions=3, config=cfg["algorithm"], seed=0)
    history = agent.train(env=env, num_episodes=10)
    assert len(history["episode_reward"]) == 10

    save_path = agent.save(tmp_path / "q_test.npz")
    loaded = TabularQLearningAgent.load(save_path)

    obs, _ = env.reset(seed=1000)
    act_orig, _ = agent.predict(obs, deterministic=True)
    act_load, _ = loaded.predict(obs, deterministic=True)
    assert act_orig == act_load
    assert act_load in (0, 1, 2)


def test_dqn_train_save_load_predict(tmp_path: Path) -> None:
    cfg = load_config(algorithm="dqn")
    env = UAVBatteryEnv(config=cfg)
    env.reset(seed=0)
    agent = DQNAgent(env=env, config=cfg["algorithm"], seed=0)
    agent.train(total_timesteps=128)

    save_path = agent.save(tmp_path / "dqn_test.zip")
    loaded = DQNAgent.load(save_path)

    obs, _ = env.reset(seed=1000)
    act_orig, _ = agent.predict(obs, deterministic=True)
    act_load, _ = loaded.predict(obs, deterministic=True)
    assert act_orig == act_load
    assert act_load in (0, 1, 2)


def test_ppo_train_save_load_predict(tmp_path: Path) -> None:
    cfg = load_config(algorithm="ppo")
    algo_cfg = dict(cfg["algorithm"])
    algo_cfg["n_steps"] = 64
    algo_cfg["batch_size"] = 32
    env = UAVBatteryEnv(config=cfg)
    env.reset(seed=0)
    agent = PPOAgent(env=env, config=algo_cfg, seed=0)
    agent.train(total_timesteps=128)

    save_path = agent.save(tmp_path / "ppo_test.zip")
    loaded = PPOAgent.load(save_path)

    obs, _ = env.reset(seed=1000)
    act_orig, _ = agent.predict(obs, deterministic=True)
    act_load, _ = loaded.predict(obs, deterministic=True)
    assert act_orig == act_load
    assert act_load in (0, 1, 2)


def test_q_learning_non_uniform_bin_edges_persistence(tmp_path: Path) -> None:
    cfg = load_config(algorithm="q_learning")
    agent = TabularQLearningAgent(num_actions=3, config=cfg["algorithm"], seed=0)
    assert agent.bins == (6, 5, 4, 3, 5, 5, 5)
    assert np.allclose(agent.bin_edges[0], [0.12, 0.18, 0.25, 0.40, 0.65])

    save_path = agent.save(tmp_path / "q_nonuniform.npz")
    loaded = TabularQLearningAgent.load(save_path)
    assert loaded.bins == (6, 5, 4, 3, 5, 5, 5)
    assert np.allclose(loaded.bin_edges[0], [0.12, 0.18, 0.25, 0.40, 0.65])

    env = UAVBatteryEnv(config=cfg)
    summary, traj_df, _ = run_episode(env=env, policy=loaded, seed=1000)
    beh = compute_behavior_metrics(traj_df, pd.DataFrame([summary]))
    assert beh["total_decision_steps"] == summary["num_steps"]
    assert beh["action_0_count"] + beh["action_1_count"] + beh["action_2_count"] == summary["num_steps"]


def test_consistent_statistical_aggregation_and_plots(tmp_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pytest

    from uav_battery_rl.evaluation.metrics import summarize_by_algorithm, summarize_by_training_seed
    from uav_battery_rl.visualization.training_curves import (
        plot_action_proportions_vs_soc,
        plot_algorithm_comparison,
        plot_training_curves,
    )
    from uav_battery_rl.visualization.trajectory import plot_speed_vs_cumulative_distance

    # Synthetic balanced 2-scenario, 2-seed RL vs 1-seed baseline table
    rows = [
        {"algorithm": "fixed_speed", "training_seed": None, "eval_seed": 1000, "scenario_feasible": True, "mission_success": True, "total_energy_wh": 8.0, "flight_duration_s": 100.0, "final_soc": 0.9, "episode_reward": 90.0, "max_temp_c": 26.0, "final_stress": 100.0},
        {"algorithm": "fixed_speed", "training_seed": None, "eval_seed": 1001, "scenario_feasible": False, "mission_success": False, "total_energy_wh": 10.0, "flight_duration_s": 120.0, "final_soc": 0.01, "episode_reward": -10.0, "max_temp_c": 27.0, "final_stress": 200.0},
        {"algorithm": "q_learning", "training_seed": 0, "eval_seed": 1000, "scenario_feasible": True, "mission_success": True, "total_energy_wh": 7.0, "flight_duration_s": 110.0, "final_soc": 0.92, "episode_reward": 92.0, "max_temp_c": 25.5, "final_stress": 80.0},
        {"algorithm": "q_learning", "training_seed": 0, "eval_seed": 1001, "scenario_feasible": False, "mission_success": False, "total_energy_wh": 9.0, "flight_duration_s": 130.0, "final_soc": 0.01, "episode_reward": -8.0, "max_temp_c": 26.5, "final_stress": 180.0},
        {"algorithm": "q_learning", "training_seed": 1, "eval_seed": 1000, "scenario_feasible": True, "mission_success": True, "total_energy_wh": 7.4, "flight_duration_s": 114.0, "final_soc": 0.91, "episode_reward": 94.0, "max_temp_c": 25.6, "final_stress": 82.0},
        {"algorithm": "q_learning", "training_seed": 1, "eval_seed": 1001, "scenario_feasible": False, "mission_success": False, "total_energy_wh": 9.4, "flight_duration_s": 134.0, "final_soc": 0.01, "episode_reward": -6.0, "max_temp_c": 26.6, "final_stress": 182.0},
    ]
    df = pd.DataFrame(rows)
    summary = summarize_by_algorithm(df)
    seeds_df = summarize_by_training_seed(df)
    assert len(seeds_df) == 3

    q_row = summary[summary["algorithm"] == "q_learning"].iloc[0]
    assert q_row["total_eval_scenarios"] == 2
    assert q_row["feasible_scenarios"] == 1
    assert q_row["infeasible_scenarios"] == 1
    assert q_row["infeasible_failures"] == 2
    assert q_row["algorithm_failures"] == 0
    assert q_row["feasible_completion_rate_mean"] == pytest.approx(1.0)
    # Scenario std uses scenario means [93.0, -7.0] -> sample std = sqrt(((50)^2 + (-50)^2)/1) = 70.7107
    assert q_row["episode_reward_scenario_std"] == pytest.approx(70.710678, rel=1e-4)
    # Seed std uses seed means [42.0, 44.0] -> sample std = sqrt((1 + 1)/1) = 1.4142
    assert q_row["episode_reward_seed_std"] == pytest.approx(1.414213, rel=1e-4)

    fig_comp = plot_algorithm_comparison(summary, save_path=tmp_path / "comp.png")
    plt.close(fig_comp)

    logs = {
        "q_learning_seed0": pd.DataFrame({"episode": [1, 2, 3], "episode_reward": [10.0, 20.0, 30.0]}),
        "q_learning_seed1": pd.DataFrame({"episode": [1, 2, 3, 4], "episode_reward": [12.0, 22.0, 32.0, 40.0]}),
    }
    fig_tr = plot_training_curves(logs, rolling_window=2, save_path=tmp_path / "train.png")
    plt.close(fig_tr)

    env = UAVBatteryEnv(config=load_config())
    from uav_battery_rl.baselines.fixed_speed import FixedSpeedBaseline
    _, tdf, _ = run_episode(env=env, policy=FixedSpeedBaseline(), seed=1000)
    tdf_plot = tdf.copy()
    tdf_plot["algorithm"] = "fixed_speed"
    fig_prop = plot_action_proportions_vs_soc(tdf_plot, save_path=tmp_path / "props.png")
    plt.close(fig_prop)
    fig_dist = plot_speed_vs_cumulative_distance({"Fixed Speed": tdf}, save_path=tmp_path / "dist.png")
    plt.close(fig_dist)


def test_successful_only_paired_comparisons_and_edge_cases(tmp_path: Path) -> None:
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pytest

    from uav_battery_rl.evaluation.metrics import (
        compute_paired_comparisons,
        holm_bonferroni,
        summarize_by_algorithm,
        summarize_successful_missions,
    )
    from uav_battery_rl.visualization.training_curves import (
        plot_paired_policy_comparison,
        plot_successful_mission_comparison,
    )

    # Holm-Bonferroni check (including NaN preservation)
    adj = holm_bonferroni([0.01, 0.04, 0.03, float("nan")])
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)
    assert math.isnan(adj[3])

    # Synthetic 6-scenario dataset with:
    # - Seed 1002 physically infeasible (all fail, must NOT be counted as successful)
    # - Seed 1005 fixed_speed fails while RL succeeds (unmatched for successful-only pairing!)
    rows = []
    for s in range(1000, 1006):
        feas = s != 1002
        fs_succ = feas and (s != 1005)
        rows.append({
            "algorithm": "fixed_speed", "training_seed": None, "eval_seed": s,
            "scenario_feasible": feas, "mission_success": fs_succ,
            "total_energy_wh": 10.0 + (s - 1000) * 0.5, "flight_duration_s": 100.0 + (s - 1000) * 5.0,
            "final_soc": 0.5 if fs_succ else 0.01, "episode_reward": 90.0 if fs_succ else -5.0,
            "max_temp_c": 26.0, "final_stress": 100.0,
        })
        rows.append({
            "algorithm": "energy_efficient", "training_seed": None, "eval_seed": s,
            "scenario_feasible": feas, "mission_success": feas,
            "total_energy_wh": 9.0 + (s - 1000) * 0.5, "flight_duration_s": 140.0 + (s - 1000) * 5.0,
            "final_soc": 0.55 if feas else 0.01, "episode_reward": 91.0 if feas else -3.0,
            "max_temp_c": 25.5, "final_stress": 80.0,
        })
        for tr_seed in (0, 1, 2):
            rows.append({
                "algorithm": "q_learning", "training_seed": tr_seed, "eval_seed": s,
                "scenario_feasible": feas, "mission_success": feas,
                "total_energy_wh": 9.5 + (s - 1000) * 0.5 + tr_seed * 0.05,
                "flight_duration_s": 115.0 + (s - 1000) * 5.0 + tr_seed * 0.5,
                "final_soc": 0.52 if feas else 0.01, "episode_reward": 93.0 + tr_seed * 0.1 if feas else -4.0,
                "max_temp_c": 25.8, "final_stress": 90.0,
            })

    df = pd.DataFrame(rows)
    succ_df = summarize_successful_missions(df)
    full_df = summarize_by_algorithm(df)
    assert "successful_mission_energy_mean_wh" in full_df.columns

    fs_s = succ_df[succ_df["algorithm"] == "fixed_speed"].iloc[0]
    q_s = succ_df[succ_df["algorithm"] == "q_learning"].iloc[0]
    assert fs_s["successful_mission_count"] == 4  # 1000, 1001, 1003, 1004 (1002 infeasible, 1005 failed)
    assert fs_s["algorithm_failures"] == 1
    assert fs_s["infeasible_failures"] == 1
    assert q_s["successful_mission_count"] == 15  # 5 feasible scenarios * 3 training seeds
    assert q_s["successful_unique_scenarios"] == 5
    assert q_s["infeasible_failures"] == 3
    assert q_s["algorithm_failures"] == 0

    paired_df = compute_paired_comparisons(df, rl_algorithms=("q_learning",), baselines=("fixed_speed", "energy_efficient"))
    q_fs_eng = paired_df[(paired_df["comparison"] == "q_learning vs fixed_speed") & (paired_df["metric"] == "total_energy_wh")].iloc[0]
    assert q_fs_eng["n_paired_scenarios"] == 4  # strictly matched feasible successful scenarios
    q_ee_eng = paired_df[(paired_df["comparison"] == "q_learning vs energy_efficient") & (paired_df["metric"] == "total_energy_wh")].iloc[0]
    assert q_ee_eng["n_paired_scenarios"] == 5

    # Plots render cleanly
    fig1 = plot_successful_mission_comparison(succ_df, save_path=tmp_path / "succ.png")
    plt.close(fig1)
    fig2 = plot_paired_policy_comparison(paired_df, save_path=tmp_path / "paired.png")
    plt.close(fig2)

    # Edge case: insufficient matched observations (only 1 feasible scenario, or missing policy)
    tiny_df = df[df["eval_seed"].isin([1000, 1002])].copy()
    tiny_paired = compute_paired_comparisons(tiny_df, rl_algorithms=("q_learning", "dqn"), baselines=("fixed_speed",))
    q_tiny_eng = tiny_paired[(tiny_paired["rl_algorithm"] == "q_learning") & (tiny_paired["metric"] == "total_energy_wh")].iloc[0]
    assert q_tiny_eng["n_paired_scenarios"] == 1
    assert q_tiny_eng["test_used"] == "insufficient_pairs"
    assert math.isnan(q_tiny_eng["p_value"])
    dqn_tiny = tiny_paired[tiny_paired["rl_algorithm"] == "dqn"].iloc[0]
    assert dqn_tiny["test_used"] == "unavailable"
    assert math.isnan(dqn_tiny["p_value"])

    # Clustered completion test preserves partial K=3 seed failures (no >=0.5 thresholding!)
    # Construct scenario 1005 where 2/3 RL seeds succeed and 1/3 fails vs energy_efficient (1.0)
    frac_rows = []
    for s in range(1000, 1010):
        frac_rows.append({
            "algorithm": "energy_efficient", "training_seed": None, "eval_seed": s,
            "scenario_feasible": True, "mission_success": True,
            "total_energy_wh": 9.0, "flight_duration_s": 140.0,
            "final_soc": 0.5, "episode_reward": 90.0, "max_temp_c": 25.5, "final_stress": 80.0,
        })
        for tr_seed in (0, 1, 2):
            # Seed 0 fails on scenarios 1005..1009 -> scenario mean is 2/3 (>0.5!)
            rl_ok = not (s >= 1005 and tr_seed == 0)
            # Skewed reward: mostly -0.5 vs energy_efficient, but -80 on failed seed 0 runs
            rew = 89.5 if rl_ok else 10.0
            frac_rows.append({
                "algorithm": "dqn", "training_seed": tr_seed, "eval_seed": s,
                "scenario_feasible": True, "mission_success": rl_ok,
                "total_energy_wh": 9.2, "flight_duration_s": 130.0,
                "final_soc": 0.48, "episode_reward": rew, "max_temp_c": 25.7, "final_stress": 85.0,
            })
    frac_paired = compute_paired_comparisons(pd.DataFrame(frac_rows), rl_algorithms=("dqn",), baselines=("energy_efficient",))
    comp_row = frac_paired[frac_paired["metric"] == "mission_completion"].iloc[0]
    assert comp_row["test_used"] == "clustered_sign_flip_exact"
    assert comp_row["n_nonzero_scenarios"] == 5  # all 5 partial-failure scenarios preserved!
    assert comp_row["mean_paired_diff"] == pytest.approx(-1.0 / 6.0)
    assert comp_row["p_value"] == pytest.approx(2.0 / 32.0)  # exact 2 / 2^5 = 0.0625

    # Verify Wilcoxon uses Hodges-Lehmann + Walsh CI (not Student-t CI)
    rew_row = frac_paired[frac_paired["metric"] == "episode_reward"].iloc[0]
    assert rew_row["test_used"] == "wilcoxon_signed_rank"
    assert rew_row["estimate_type"] == "hodges_lehmann_pseudomedian"
    assert rew_row["ci95_type"] == "walsh_hodges_lehmann"
    assert rew_row["ci95_low"] <= rew_row["primary_estimate"] <= rew_row["ci95_high"]
