"""Energy-efficient heuristic baseline policy minimizing P(v) / v."""

from __future__ import annotations

from typing import Any

import numpy as np

from uav_battery_rl.environment.power_model import UAVPowerModel
from uav_battery_rl.environment.uav_env import DEFAULT_ACTION_SPEEDS


class EnergyEfficientBaseline:
    """Evaluates P(v) / v across available discrete speeds and picks the minimum."""

    def __init__(
        self,
        power_model: UAVPowerModel | None = None,
        action_speeds: dict[int, float] | None = None,
    ) -> None:
        self.power_model = power_model if power_model is not None else UAVPowerModel()
        speeds = action_speeds if action_speeds is not None else DEFAULT_ACTION_SPEEDS
        self.action_speeds = {int(k): float(v) for k, v in speeds.items()}

        self.energy_per_distance_by_action: dict[int, float] = {
            act: self.power_model.energy_per_distance(spd)
            for act, spd in self.action_speeds.items()
        }
        self.best_action: int = min(
            self.energy_per_distance_by_action,
            key=lambda act: self.energy_per_distance_by_action[act],
        )
        self.best_speed_mps: float = self.action_speeds[self.best_action]
        self.name = f"EnergyEfficient({self.best_speed_mps:.0f}m/s)"

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[int, Any]:
        """Return the action minimizing energy per unit distance P(v) / v."""
        _ = observation, deterministic
        return self.best_action, None
