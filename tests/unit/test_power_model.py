"""Unit tests for the UAV speed-dependent power model and energy-efficient baseline."""

from __future__ import annotations

import pytest

from uav_battery_rl.baselines.energy_efficient import EnergyEfficientBaseline
from uav_battery_rl.baselines.fixed_speed import FixedSpeedBaseline
from uav_battery_rl.environment.power_model import PowerModelConfig, UAVPowerModel


def test_power_model_equation_and_energy() -> None:
    pm = UAVPowerModel(PowerModelConfig(p_hover_w=100.0, k_v=0.8))

    assert pm.compute_power(5.0) == pytest.approx(120.0)
    assert pm.compute_power(10.0) == pytest.approx(180.0)
    assert pm.compute_power(15.0) == pytest.approx(280.0)

    assert pm.compute_step_energy_wh(10.0, 5.0) == pytest.approx(180.0 * 5.0 / 3600.0)
    assert pm.energy_per_distance(5.0) == pytest.approx(24.0)
    assert pm.energy_per_distance(10.0) == pytest.approx(18.0)
    assert pm.energy_per_distance(15.0) == pytest.approx(280.0 / 15.0)


def test_power_model_invalid_inputs() -> None:
    pm = UAVPowerModel()
    with pytest.raises(ValueError):
        pm.compute_power(-1.0)
    with pytest.raises(ValueError):
        pm.compute_step_energy_wh(10.0, 0.0)
    with pytest.raises(ValueError):
        pm.energy_per_distance(0.0)


def test_baselines_select_expected_actions() -> None:
    pm = UAVPowerModel(PowerModelConfig(p_hover_w=100.0, k_v=0.8))
    ee = EnergyEfficientBaseline(power_model=pm)
    fs = FixedSpeedBaseline()

    # For P_hover=100, k_v=0.8, 10 m/s (action 1) minimizes P(v)/v
    assert ee.best_action == 1
    assert ee.best_speed_mps == pytest.approx(10.0)

    # Verify EnergyEfficientBaseline updates dynamically for different parameters
    pm_high_hover = UAVPowerModel(PowerModelConfig(p_hover_w=300.0, k_v=0.2))
    ee_fast = EnergyEfficientBaseline(power_model=pm_high_hover)
    assert ee_fast.best_action == 2

    # Fixed speed defaults to action 2 (15 m/s)
    assert fs.action == 2
    assert fs.speed_mps == pytest.approx(15.0)
