"""Integration tests for battery-environment coupling and failure handling."""

from __future__ import annotations

import copy

import pytest

from uav_battery_rl.environment.uav_env import UAVBatteryEnv
from uav_battery_rl.utils.config_loader import load_config


def test_low_soc_leads_to_battery_depletion_termination() -> None:
    env = UAVBatteryEnv(config=load_config())
    env.reset(seed=1000, options={"initial_soc": 0.002})

    done = False
    info = {}
    while not done:
        _, _, terminated, truncated, info = env.step(2)
        done = terminated or truncated

    assert terminated is True
    assert info["mission_success"] is False
    assert info["termination_reason"] in {"battery_depleted", "cutoff_voltage", "infeasible_power"}


def test_infeasible_power_handled_safely_in_environment() -> None:
    cfg = copy.deepcopy(load_config())
    cfg["power_model"]["p_hover_w"] = 100000.0
    env = UAVBatteryEnv(config=cfg)
    env.reset(seed=1000)

    obs, reward, terminated, truncated, info = env.step(2)
    assert terminated is True
    assert truncated is False
    assert info["mission_success"] is False
    assert info["termination_reason"] == "infeasible_power"
    assert reward < 0.0
    assert obs.shape == (7,)


def test_energy_tracking_no_double_subtraction() -> None:
    env = UAVBatteryEnv(config=load_config())
    env.reset(seed=1001)

    expected_energy = 0.0
    for _ in range(5):
        _, _, terminated, truncated, info = env.step(1)
        expected_energy += 180.0 * 5.0 / 3600.0
        assert info["total_energy_wh"] == pytest.approx(expected_energy, rel=1e-6)
        assert env.battery.total_energy_wh == pytest.approx(expected_energy, rel=1e-6)
        if terminated or truncated:
            break
