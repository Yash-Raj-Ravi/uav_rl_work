"""Unit tests for the advanced 6S LiPo battery model."""

from __future__ import annotations

import math

import pytest

from uav_battery_rl.battery.battery_model import (
    BatteryConfig,
    BatteryDepletedError,
    BatteryModel,
    InfeasiblePowerError,
)


def test_initial_conditions_and_reset() -> None:
    model = BatteryModel()
    state = model.reset()

    assert state["soc"] == pytest.approx(1.0)
    assert state["temp"] == pytest.approx(25.0)
    assert state["stress"] == pytest.approx(0.0)
    assert state["v1"] == pytest.approx(0.0)
    assert state["current"] == pytest.approx(0.0)
    assert state["voltage"] == pytest.approx(model.compute_ocv(1.0))
    assert state["depleted"] is False


def test_ocv_monotonic_and_expected_endpoints() -> None:
    model = BatteryModel()
    ocv_empty = model.compute_ocv(0.0)
    ocv_mid = model.compute_ocv(0.5)
    ocv_full = model.compute_ocv(1.0)

    assert ocv_empty == pytest.approx(6.0 * (3.3 - 0.3), rel=1e-6)
    assert ocv_full == pytest.approx(6.0 * (3.3 + 0.9 - 0.3 * math.exp(-20.0)), rel=1e-6)
    assert ocv_empty < ocv_mid < ocv_full


def test_electrical_consistency_power_equals_v_times_i() -> None:
    model = BatteryModel()
    model.reset()
    power_w = 280.0
    out = model.step(power_W=power_w, dt=5.0)

    assert out["voltage"] * out["current"] == pytest.approx(power_w, rel=1e-6)
    assert out["energy_wh"] == pytest.approx(power_w * 5.0 / 3600.0, rel=1e-6)
    assert out["voltage"] < out["ocv"]
    assert out["v1"] > 0.0


def test_peukert_correction_effect() -> None:
    cfg_on = BatteryConfig(use_peukert=True, use_rc=False, use_thermal=False, use_temp_capacity=False)
    cfg_off = BatteryConfig(use_peukert=False, use_rc=False, use_thermal=False, use_temp_capacity=False)

    m_on = BatteryModel(cfg_on)
    m_off = BatteryModel(cfg_off)
    m_on.reset()
    m_off.reset()

    # At 280 W and ~25 V, I > 11 A > I_ref (5 A), so Peukert increases effective discharge
    out_on = m_on.step(power_W=280.0, dt=10.0)
    out_off = m_off.step(power_W=280.0, dt=10.0)

    assert out_on["i_eff"] > out_off["i_eff"]
    assert out_on["soc"] < out_off["soc"]


def test_rc_polarization_builds_and_relaxes() -> None:
    cfg = BatteryConfig(use_rc=True, use_thermal=False, use_peukert=False, use_temp_capacity=False)
    model = BatteryModel(cfg)
    model.reset()

    s1 = model.step(power_W=280.0, dt=5.0)
    v1_after_load = s1["v1"]
    assert v1_after_load > 0.0

    # Under zero power, RC polarization voltage relaxes toward 0
    s2 = model.step(power_W=0.0, dt=5.0)
    assert 0.0 < s2["v1"] < v1_after_load


def test_thermal_heating_and_cooling() -> None:
    cfg = BatteryConfig(use_thermal=True, ambient_temp_c=25.0, initial_temp_c=25.0)
    model = BatteryModel(cfg)
    model.reset()

    heated = model.step(power_W=400.0, dt=30.0)
    assert heated["temp"] > 25.0

    # Zero load cools toward ambient temperature
    cooled = model.step(power_W=0.0, dt=30.0)
    assert 25.0 < cooled["temp"] < heated["temp"]


def test_temperature_dependent_capacity() -> None:
    cfg = BatteryConfig(use_temp_capacity=True, temp_capacity_ref_c=20.0, temp_capacity_alpha=0.005)
    model = BatteryModel(cfg)

    q_cold = model.compute_effective_capacity(temp_c=0.0)
    q_warm = model.compute_effective_capacity(temp_c=25.0)

    assert q_cold == pytest.approx(5.0 * (1.0 - 0.005 * 20.0))
    assert q_warm == pytest.approx(5.0)
    assert q_cold < q_warm


def test_degradation_stress_accumulation() -> None:
    model = BatteryModel()
    model.reset()

    out1 = model.step(power_W=280.0, dt=5.0)
    expected_s1 = ((out1["current"] / 5.0) ** 2) * 5.0
    assert out1["stress"] == pytest.approx(expected_s1, rel=1e-6)

    out2 = model.step(power_W=280.0, dt=5.0)
    assert out2["stress"] > out1["stress"]


def test_feature_switches_disable_components() -> None:
    cfg = BatteryConfig(
        use_peukert=False,
        use_rc=False,
        use_thermal=False,
        use_temp_capacity=False,
        use_degradation=False,
    )
    model = BatteryModel(cfg)
    model.reset(initial_temp=0.0)

    out = model.step(power_W=200.0, dt=5.0)
    assert out["v1"] == pytest.approx(0.0)
    assert out["temp"] == pytest.approx(0.0)
    assert out["stress"] == pytest.approx(0.0)
    assert out["i_eff"] == pytest.approx(out["current"])
    assert out["q_eff_ah"] == pytest.approx(5.0)


def test_invalid_inputs_raise_value_error() -> None:
    model = BatteryModel()
    model.reset()

    with pytest.raises(ValueError):
        model.step(power_W=-10.0, dt=5.0)
    with pytest.raises(ValueError):
        model.step(power_W=float("nan"), dt=5.0)
    with pytest.raises(ValueError):
        model.step(power_W=100.0, dt=0.0)
    with pytest.raises(ValueError):
        model.step(power_W=100.0, dt=-1.0)
    with pytest.raises(ValueError):
        model.reset(initial_soc=1.5)


def test_infeasible_power_raises_explicit_exception() -> None:
    model = BatteryModel()
    model.reset()
    p_max = model.max_deliverable_power()

    with pytest.raises(InfeasiblePowerError):
        model.step(power_W=p_max + 500.0, dt=5.0)


def test_depleted_battery_raises_exception() -> None:
    model = BatteryModel()
    model.reset(initial_soc=0.0)

    with pytest.raises(BatteryDepletedError):
        model.step(power_W=100.0, dt=5.0)
