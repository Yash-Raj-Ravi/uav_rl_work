"""Configurable reward function for adaptive UAV speed and battery management."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RewardConfig:
    """Weights and thresholds for the UAV battery RL reward function."""

    discount_factor: float = 0.99
    progress_weight: float = 10.0
    waypoint_bonus: float = 10.0
    goal_completion_bonus: float = 50.0
    energy_penalty_weight: float = 2.0
    time_penalty_weight: float = 0.005
    battery_depletion_penalty: float = 50.0
    temp_penalty_weight: float = 0.5
    temp_threshold_c: float = 45.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> RewardConfig:
        reward_cfg = cfg.get("reward", cfg)
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in reward_cfg.items() if k in valid_fields and v is not None}
        return cls(**filtered)


class RewardCalculator:
    """Computes step rewards balancing progress, mission success, energy, time, and safety."""

    def __init__(self, config: RewardConfig | dict[str, Any] | None = None) -> None:
        if config is None:
            self.config = RewardConfig()
        elif isinstance(config, RewardConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = RewardConfig.from_dict(config)
        else:
            raise TypeError(f"Expected RewardConfig, dict, or None; got {type(config).__name__}")

    def compute(
        self,
        *,
        prev_dist_to_step_target: float,
        new_dist_to_step_target: float,
        max_distance: float,
        waypoint_reached: bool,
        landed_home: bool,
        energy_step_wh: float,
        dt_seconds: float,
        temp_c: float,
        battery_depleted: bool,
        mission_failed: bool = False,
    ) -> tuple[float, dict[str, float]]:
        """Compute scalar step reward and per-component breakdown.

        Progress is measured against the target active during the step
        (``prev_dist_to_step_target - new_dist_to_step_target``) so that switching
        to the next waypoint upon arrival does not introduce an artificial penalty.
        """
        c = self.config
        norm_scale = max(float(max_distance), 1e-6)
        progress_delta = max(0.0, float(prev_dist_to_step_target) - float(new_dist_to_step_target))

        r_progress = c.progress_weight * (progress_delta / norm_scale)
        r_waypoint = c.waypoint_bonus if waypoint_reached else 0.0
        r_goal = c.goal_completion_bonus if landed_home else 0.0
        r_energy = -c.energy_penalty_weight * float(energy_step_wh)
        r_time = -c.time_penalty_weight * float(dt_seconds)
        r_temp = -c.temp_penalty_weight * max(0.0, float(temp_c) - c.temp_threshold_c)
        r_failure = -c.battery_depletion_penalty if (battery_depleted or mission_failed) else 0.0

        total = r_progress + r_waypoint + r_goal + r_energy + r_time + r_temp + r_failure
        breakdown = {
            "progress": float(r_progress),
            "waypoint": float(r_waypoint),
            "goal": float(r_goal),
            "energy": float(r_energy),
            "time": float(r_time),
            "temperature": float(r_temp),
            "failure": float(r_failure),
            "total": float(total),
        }
        return float(total), breakdown
