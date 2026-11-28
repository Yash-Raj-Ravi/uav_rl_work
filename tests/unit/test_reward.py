"""Unit tests for the UAV battery RL reward calculator."""

from __future__ import annotations

import pytest

from uav_battery_rl.environment.reward import RewardCalculator, RewardConfig


def test_reward_stationary_vs_progress() -> None:
    calc = RewardCalculator(RewardConfig())

    r_stationary, b_stat = calc.compute(
        prev_dist_to_step_target=100.0,
        new_dist_to_step_target=100.0,
        max_distance=707.1,
        waypoint_reached=False,
        landed_home=False,
        energy_step_wh=0.2,
        dt_seconds=5.0,
        temp_c=25.0,
        battery_depleted=False,
    )
    assert b_stat["progress"] == pytest.approx(0.0)
    assert r_stationary < 0.0

    r_moving, b_mov = calc.compute(
        prev_dist_to_step_target=100.0,
        new_dist_to_step_target=50.0,
        max_distance=707.1,
        waypoint_reached=False,
        landed_home=False,
        energy_step_wh=0.2,
        dt_seconds=5.0,
        temp_c=25.0,
        battery_depleted=False,
    )
    assert b_mov["progress"] > 0.0
    assert r_moving > r_stationary


def test_waypoint_goal_depletion_and_temperature_terms() -> None:
    calc = RewardCalculator(RewardConfig())

    _, b_wp = calc.compute(
        prev_dist_to_step_target=40.0,
        new_dist_to_step_target=0.0,
        max_distance=707.1,
        waypoint_reached=True,
        landed_home=False,
        energy_step_wh=0.25,
        dt_seconds=5.0,
        temp_c=50.0,
        battery_depleted=False,
    )
    assert b_wp["waypoint"] == pytest.approx(calc.config.waypoint_bonus)
    assert b_wp["progress"] > 0.0
    assert b_wp["temperature"] < 0.0

    _, b_goal = calc.compute(
        prev_dist_to_step_target=30.0,
        new_dist_to_step_target=0.0,
        max_distance=707.1,
        waypoint_reached=False,
        landed_home=True,
        energy_step_wh=0.25,
        dt_seconds=5.0,
        temp_c=25.0,
        battery_depleted=False,
    )
    assert b_goal["goal"] == pytest.approx(calc.config.goal_completion_bonus)

    r_depl, b_depl = calc.compute(
        prev_dist_to_step_target=100.0,
        new_dist_to_step_target=100.0,
        max_distance=707.1,
        waypoint_reached=False,
        landed_home=False,
        energy_step_wh=0.25,
        dt_seconds=5.0,
        temp_c=25.0,
        battery_depleted=True,
    )
    assert b_depl["failure"] == pytest.approx(-calc.config.battery_depletion_penalty)
    assert r_depl < -40.0
