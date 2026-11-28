"""Gymnasium-compatible 2D UAV navigation and battery management environment."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from uav_battery_rl.battery.battery_model import (
    BatteryDepletedError,
    BatteryModel,
    InfeasiblePowerError,
)
from uav_battery_rl.environment.navigation import NavigationConfig, WaypointNavigator
from uav_battery_rl.environment.power_model import PowerModelConfig, UAVPowerModel
from uav_battery_rl.environment.reward import RewardCalculator, RewardConfig
from uav_battery_rl.utils.config_loader import load_config


DEFAULT_ACTION_SPEEDS: dict[int, float] = {0: 5.0, 1: 10.0, 2: 15.0}


class UAVBatteryEnv(gym.Env):
    """2D autonomous UAV waypoint-navigation environment with electro-thermal battery dynamics."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else load_config()

        env_cfg = self.config.get("environment", {})
        self.dt_seconds: float = float(env_cfg.get("dt_seconds", 5.0))
        self.max_episode_steps: int = int(env_cfg.get("max_episode_steps", 200))

        raw_speeds = env_cfg.get("action_speeds_mps", DEFAULT_ACTION_SPEEDS)
        self.action_speeds: dict[int, float] = {
            int(k): float(v) for k, v in raw_speeds.items()
        }
        if sorted(self.action_speeds.keys()) != [0, 1, 2]:
            raise ValueError(f"Action mapping must define keys 0, 1, 2; got {self.action_speeds}")
        self.max_speed_mps: float = max(self.action_speeds.values())

        self.navigator = WaypointNavigator(NavigationConfig.from_dict(self.config))
        self.power_model = UAVPowerModel(PowerModelConfig.from_dict(self.config))
        self.battery = BatteryModel(self.config)
        self.reward_calculator = RewardCalculator(RewardConfig.from_dict(self.config))

        self.v_min_norm: float = float(self.battery.config.cutoff_voltage_v)
        self.v_max_norm: float = float(self.battery.compute_ocv(1.0))
        self.t_min_norm: float = float(self.battery.config.temp_min_norm_c)
        self.t_max_norm: float = float(self.battery.config.temp_max_norm_c)

        self.action_space = spaces.Discrete(len(self.action_speeds))
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(7,),
            dtype=np.float32,
        )

        self.current_speed_mps: float = 0.0
        self.step_count: int = 0
        self.elapsed_time_s: float = 0.0
        self.total_energy_wh: float = 0.0
        self.episode_reward: float = 0.0
        self.max_temp_c: float = self.battery.config.initial_temp_c
        self.last_battery_state: dict[str, Any] = {}
        self._feasibility_battery = BatteryModel(self.config)
        self.scenario_meta: dict[str, Any] = {
            "initial_soc": float(self.battery.config.initial_soc),
            "layout_mode": "random",
            "planned_distance_m": 0.0,
            "scenario_feasible": True,
            "feasible_actions": [0, 1, 2],
        }

    def _assess_scenario_feasibility(self) -> dict[str, Any]:
        """Check which discrete constant speeds can physically complete the current layout."""
        pts = (
            [self.navigator.home]
            + [self.navigator.waypoints[i] for i in range(len(self.navigator.waypoints))]
            + [self.navigator.home]
        )
        leg_distances = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
        init_soc = float(self.battery.soc)
        init_temp = float(self.battery.temp)

        feasible_actions: list[int] = []
        for action_idx, speed in sorted(self.action_speeds.items()):
            steps_needed = sum(
                max(1, int(np.ceil(max(0.0, d - self.navigator.config.waypoint_tolerance_m) / (speed * self.dt_seconds))))
                if d > self.navigator.config.waypoint_tolerance_m
                else 1
                for d in leg_distances
            )
            if steps_needed > self.max_episode_steps:
                continue
            self._feasibility_battery.reset(initial_soc=init_soc, initial_temp=init_temp)
            power_w = self.power_model.compute_power(speed)
            ok = True
            for _ in range(steps_needed):
                try:
                    out = self._feasibility_battery.step(power_W=power_w, dt=self.dt_seconds)
                except (InfeasiblePowerError, BatteryDepletedError):
                    ok = False
                    break
                if out["depleted"] or out["cutoff_reached"]:
                    ok = False
                    break
            if ok:
                feasible_actions.append(int(action_idx))

        return {
            "initial_soc": init_soc,
            "layout_mode": self.navigator.layout_mode,
            "planned_distance_m": float(sum(leg_distances)),
            "scenario_feasible": len(feasible_actions) > 0,
            "feasible_actions": feasible_actions,
        }

    def _get_obs(self) -> np.ndarray:
        """Build the 7-element normalized float32 observation vector in [0, 1]."""
        soc = float(np.clip(self.battery.soc, 0.0, 1.0))

        v_span = max(self.v_max_norm - self.v_min_norm, 1e-6)
        voltage_norm = float(np.clip((self.battery.last_voltage - self.v_min_norm) / v_span, 0.0, 1.0))

        t_span = max(self.t_max_norm - self.t_min_norm, 1e-6)
        temp_norm = float(np.clip((self.battery.temp - self.t_min_norm) / t_span, 0.0, 1.0))

        speed_norm = float(np.clip(self.current_speed_mps / self.max_speed_mps, 0.0, 1.0))

        waypoints_norm = float(
            np.clip(
                self.navigator.remaining_waypoints / max(self.navigator.config.num_waypoints, 1),
                0.0,
                1.0,
            )
        )

        max_dist = max(self.navigator.max_distance, 1e-6)
        dist_target_norm = float(np.clip(self.navigator.distance_to_target() / max_dist, 0.0, 1.0))
        dist_home_norm = float(np.clip(self.navigator.distance_to_home() / max_dist, 0.0, 1.0))

        obs = np.array(
            [
                soc,
                voltage_norm,
                temp_norm,
                speed_norm,
                waypoints_norm,
                dist_target_norm,
                dist_home_norm,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def _build_info(
        self,
        *,
        power_w: float = 0.0,
        energy_step_wh: float = 0.0,
        mission_success: bool = False,
        termination_reason: str = "running",
        reward_breakdown: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        return {
            "position": self.navigator.position.copy(),
            "home": self.navigator.home.copy(),
            "waypoints": self.navigator.waypoints.copy(),
            "active_target": self.navigator.active_target,
            "active_waypoint_idx": self.navigator.active_waypoint_idx,
            "waypoints_completed": self.navigator.waypoints_completed,
            "remaining_waypoints": self.navigator.remaining_waypoints,
            "returning_home": self.navigator.returning_home,
            "distance_to_target_m": self.navigator.distance_to_target(),
            "distance_to_home_m": self.navigator.distance_to_home(),
            "speed_mps": float(self.current_speed_mps),
            "power_w": float(power_w),
            "energy_step_wh": float(energy_step_wh),
            "total_energy_wh": float(self.total_energy_wh),
            "soc": float(self.battery.soc),
            "voltage": float(self.battery.last_voltage),
            "current": float(self.battery.last_current),
            "temp": float(self.battery.temp),
            "max_temp": float(self.max_temp_c),
            "stress": float(self.battery.stress),
            "elapsed_time_s": float(self.elapsed_time_s),
            "step_count": int(self.step_count),
            "episode_reward": float(self.episode_reward),
            "mission_success": bool(mission_success),
            "termination_reason": termination_reason,
            "reward_breakdown": reward_breakdown or {},
            "initial_soc": float(self.scenario_meta["initial_soc"]),
            "layout_mode": str(self.scenario_meta["layout_mode"]),
            "planned_distance_m": float(self.scenario_meta["planned_distance_m"]),
            "scenario_feasible": bool(self.scenario_meta["scenario_feasible"]),
            "feasible_actions": list(self.scenario_meta["feasible_actions"]),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        opts = options or {}
        scenario_cfg = self.config.get("scenario", {})
        scenario_mode = str(opts.get("scenario_mode", scenario_cfg.get("mode", "default"))).lower().strip()

        initial_soc = opts.get("initial_soc", None)
        initial_temp = opts.get("initial_temp", None)
        layout_mode = opts.get("layout_mode", None)

        if scenario_mode == "varied":
            if initial_soc is None:
                soc_min = float(scenario_cfg.get("initial_soc_min", 0.20))
                soc_max = float(scenario_cfg.get("initial_soc_max", 1.00))
                low_prob = float(scenario_cfg.get("low_soc_focus_prob", 0.0))
                low_thresh = float(scenario_cfg.get("low_soc_threshold", soc_min))
                if low_prob > 0.0 and soc_min < low_thresh < soc_max:
                    if float(self.np_random.random()) < low_prob:
                        initial_soc = float(self.np_random.uniform(soc_min, low_thresh))
                    else:
                        initial_soc = float(self.np_random.uniform(low_thresh, soc_max))
                else:
                    initial_soc = float(self.np_random.uniform(soc_min, soc_max))
            if layout_mode is None:
                modes = list(scenario_cfg.get("layout_modes", ["random"]))
                idx = int(self.np_random.integers(0, len(modes)))
                layout_mode = str(modes[idx])
        elif layout_mode is None:
            layout_mode = "random"

        self.navigator.reset(rng=self.np_random, layout_mode=layout_mode)
        self.last_battery_state = self.battery.reset(
            initial_soc=initial_soc,
            initial_temp=initial_temp,
        )

        self.current_speed_mps = 0.0
        self.step_count = 0
        self.elapsed_time_s = 0.0
        self.total_energy_wh = 0.0
        self.episode_reward = 0.0
        self.max_temp_c = float(self.battery.temp)
        self.scenario_meta = self._assess_scenario_feasibility()

        return self._get_obs(), self._build_info(termination_reason="reset")

    def step(
        self,
        action: int | np.integer,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_int = int(action)
        if not self.action_space.contains(action_int):
            raise ValueError(f"Invalid action {action!r}; must be in {list(self.action_speeds.keys())}")

        speed_mps = self.action_speeds[action_int]
        self.current_speed_mps = speed_mps
        self.step_count += 1
        self.elapsed_time_s += self.dt_seconds

        power_w = self.power_model.compute_power(speed_mps)
        energy_step_wh = self.power_model.compute_step_energy_wh(speed_mps, self.dt_seconds)

        try:
            battery_state = self.battery.step(power_W=power_w, dt=self.dt_seconds)
        except (InfeasiblePowerError, BatteryDepletedError) as exc:
            reward, breakdown = self.reward_calculator.compute(
                prev_dist_to_step_target=self.navigator.distance_to_target(),
                new_dist_to_step_target=self.navigator.distance_to_target(),
                max_distance=self.navigator.max_distance,
                waypoint_reached=False,
                landed_home=False,
                energy_step_wh=0.0,
                dt_seconds=self.dt_seconds,
                temp_c=self.battery.temp,
                battery_depleted=True,
                mission_failed=True,
            )
            self.episode_reward += reward
            reason = (
                "infeasible_power"
                if isinstance(exc, InfeasiblePowerError)
                else "battery_depleted"
            )
            info = self._build_info(
                power_w=power_w,
                energy_step_wh=0.0,
                mission_success=False,
                termination_reason=reason,
                reward_breakdown=breakdown,
            )
            info["error"] = str(exc)
            return self._get_obs(), reward, True, False, info

        self.last_battery_state = battery_state
        self.total_energy_wh = float(battery_state["total_energy_wh"])
        self.max_temp_c = max(self.max_temp_c, float(battery_state["temp"]))

        battery_depleted = bool(battery_state["depleted"] or battery_state["cutoff_reached"])
        nav_info = self.navigator.step(speed_mps=speed_mps, dt_seconds=self.dt_seconds)

        landed_home = bool(nav_info["landed_home"]) and not battery_depleted
        mission_success = landed_home
        terminated = bool(landed_home or battery_depleted)
        truncated = bool((not terminated) and (self.step_count >= self.max_episode_steps))

        if mission_success:
            termination_reason = "mission_complete"
        elif battery_depleted:
            termination_reason = (
                "cutoff_voltage" if battery_state["cutoff_reached"] else "battery_depleted"
            )
        elif truncated:
            termination_reason = "max_steps_reached"
        else:
            termination_reason = "running"

        reward, breakdown = self.reward_calculator.compute(
            prev_dist_to_step_target=nav_info["prev_dist_to_step_target"],
            new_dist_to_step_target=nav_info["new_dist_to_step_target"],
            max_distance=self.navigator.max_distance,
            waypoint_reached=bool(nav_info["waypoint_reached"]) and not battery_depleted,
            landed_home=landed_home,
            energy_step_wh=float(battery_state["energy_wh"]),
            dt_seconds=self.dt_seconds,
            temp_c=float(battery_state["temp"]),
            battery_depleted=battery_depleted,
            mission_failed=truncated,
        )
        self.episode_reward += reward

        info = self._build_info(
            power_w=power_w,
            energy_step_wh=float(battery_state["energy_wh"]),
            mission_success=mission_success,
            termination_reason=termination_reason,
            reward_breakdown=breakdown,
        )
        return self._get_obs(), reward, terminated, truncated, info
