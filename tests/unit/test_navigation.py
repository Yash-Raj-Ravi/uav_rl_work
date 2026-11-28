"""Unit tests for 2D UAV waypoint navigation and return-home behavior."""

from __future__ import annotations

import numpy as np
import pytest

from uav_battery_rl.environment.navigation import NavigationConfig, WaypointNavigator


def test_reproducible_waypoint_generation_and_home_origin() -> None:
    nav1 = WaypointNavigator(NavigationConfig())
    nav2 = WaypointNavigator(NavigationConfig())

    nav1.reset(rng=np.random.default_rng(123))
    nav2.reset(rng=np.random.default_rng(123))

    assert np.allclose(nav1.position, [0.0, 0.0])
    assert nav1.waypoints.shape == (4, 2)
    assert np.allclose(nav1.waypoints, nav2.waypoints)
    assert nav1.remaining_waypoints == 4
    assert nav1.returning_home is False


def test_no_overshoot_and_sequential_waypoint_and_home_completion() -> None:
    nav = WaypointNavigator(NavigationConfig())
    nav.reset(rng=np.random.default_rng(7))

    # Place waypoints along x-axis to test exact stopping without overshoot
    nav.waypoints = np.array(
        [[50.0, 0.0], [100.0, 0.0], [150.0, 0.0], [200.0, 0.0]],
        dtype=np.float64,
    )

    # Step distance 15 * 5 = 75 m > 50 m to WP1 -> must stop exactly at (50, 0)
    res1 = nav.step(speed_mps=15.0, dt_seconds=5.0)
    assert res1["waypoint_reached"] is True
    assert np.allclose(nav.position, [50.0, 0.0])
    assert nav.remaining_waypoints == 3
    assert np.allclose(nav.active_target, [100.0, 0.0])

    # Visit remaining 3 waypoints
    for expected_pos in ([100.0, 0.0], [150.0, 0.0], [200.0, 0.0]):
        res = nav.step(speed_mps=15.0, dt_seconds=5.0)
        assert res["waypoint_reached"] is True
        assert np.allclose(nav.position, expected_pos)

    # After 4th waypoint, active target must switch to home (0, 0) and remaining=0
    assert nav.returning_home is True
    assert nav.remaining_waypoints == 0
    assert np.allclose(nav.active_target, [0.0, 0.0])

    # Fly back to home at 15 m/s (5 s -> 75 m per step; 200 m takes 3 steps)
    r_home_1 = nav.step(speed_mps=15.0, dt_seconds=5.0)
    assert r_home_1["landed_home"] is False
    r_home_2 = nav.step(speed_mps=15.0, dt_seconds=5.0)
    assert r_home_2["landed_home"] is False
    r_home_3 = nav.step(speed_mps=15.0, dt_seconds=5.0)
    assert r_home_3["landed_home"] is True
    assert nav.mission_completed is True
    assert np.allclose(nav.position, [0.0, 0.0])


def test_layout_modes_produce_distinct_distance_scales() -> None:
    nav = WaypointNavigator(NavigationConfig())
    nav.reset(rng=np.random.default_rng(10), layout_mode="short")
    short_dist = nav.total_planned_distance_m()

    nav.reset(rng=np.random.default_rng(10), layout_mode="long")
    long_dist = nav.total_planned_distance_m()

    assert short_dist < 1400.0
    assert long_dist > 2200.0
