"""Integration tests for Gymnasium UAVBatteryEnv compliance and reproducibility."""

from __future__ import annotations

from gymnasium.utils.env_checker import check_env
import numpy as np

from uav_battery_rl.environment.uav_env import UAVBatteryEnv
from uav_battery_rl.utils.config_loader import load_config


def test_gymnasium_check_env() -> None:
    env = UAVBatteryEnv(config=load_config())
    check_env(env, skip_render_check=True)


def test_observation_bounds_and_action_mapping() -> None:
    env = UAVBatteryEnv(config=load_config())
    obs, info = env.reset(seed=42)

    assert obs.shape == (7,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all((obs >= 0.0) & (obs <= 1.0))
    assert env.action_space.n == 3
    assert env.action_speeds == {0: 5.0, 1: 10.0, 2: 15.0}
    assert info["remaining_waypoints"] == 4

    for action, expected_speed in ((0, 5.0), (1, 10.0), (2, 15.0)):
        next_obs, reward, terminated, truncated, step_info = env.step(action)
        assert next_obs.shape == (7,)
        assert next_obs.dtype == np.float32
        assert np.all(np.isfinite(next_obs))
        assert np.all((next_obs >= 0.0) & (next_obs <= 1.0))
        assert np.isfinite(reward)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert step_info["speed_mps"] == expected_speed


def test_environment_reproducibility() -> None:
    cfg = load_config()
    env1 = UAVBatteryEnv(config=cfg)
    env2 = UAVBatteryEnv(config=cfg)

    obs1, info1 = env1.reset(seed=1005)
    obs2, info2 = env2.reset(seed=1005)

    assert np.allclose(obs1, obs2)
    assert np.allclose(info1["waypoints"], info2["waypoints"])

    for action in (2, 1, 0, 2, 1):
        o1, r1, t1, tr1, i1 = env1.step(action)
        o2, r2, t2, tr2, i2 = env2.step(action)
        assert np.allclose(o1, o2)
        assert np.isclose(r1, r2)
        assert t1 == t2 and tr1 == tr2
        assert np.allclose(i1["position"], i2["position"])


def test_scenario_variation_default_vs_varied_and_feasibility_reporting() -> None:
    cfg = load_config()
    env = UAVBatteryEnv(config=cfg)

    # Default benchmark mode preserves initial_soc=1.0
    _, info_def = env.reset(seed=1000, options={"scenario_mode": "default"})
    assert info_def["initial_soc"] == 1.0
    assert info_def["layout_mode"] == "random"
    assert info_def["scenario_feasible"] is True

    # Varied mode samples initial_soc across seeds reproducibly
    socs = set()
    modes = set()
    for s in range(1000, 1015):
        _, info_var = env.reset(seed=s, options={"scenario_mode": "varied"})
        socs.add(round(info_var["initial_soc"], 4))
        modes.add(info_var["layout_mode"])
    assert len(socs) > 5
    assert len(modes) >= 2

    # Explicitly infeasible scenario is flagged rather than altered
    _, info_infeas = env.reset(
        seed=1000,
        options={"initial_soc": 0.05, "layout_mode": "long"},
    )
    assert info_infeas["initial_soc"] == 0.05
    assert info_infeas["scenario_feasible"] is False
    assert info_infeas["feasible_actions"] == []
