"""Fixed-speed rule-based baseline policy."""

from __future__ import annotations

from typing import Any

import numpy as np

from uav_battery_rl.environment.uav_env import DEFAULT_ACTION_SPEEDS


class FixedSpeedBaseline:
    """Selects a constant discrete flight-speed action (default: action 2 -> 15 m/s)."""

    def __init__(
        self,
        action: int = 2,
        action_speeds: dict[int, float] | None = None,
    ) -> None:
        speeds = action_speeds if action_speeds is not None else DEFAULT_ACTION_SPEEDS
        self.action_speeds = {int(k): float(v) for k, v in speeds.items()}
        if int(action) not in self.action_speeds:
            raise ValueError(f"Invalid fixed action {action}; expected one of {list(self.action_speeds)}")
        self.action = int(action)
        self.speed_mps = self.action_speeds[self.action]
        self.name = f"FixedSpeed({self.speed_mps:.0f}m/s)"

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[int, Any]:
        """Return the fixed discrete action compatible with SB3/evaluator interface."""
        _ = observation, deterministic
        return self.action, None
