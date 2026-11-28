"""Speed-dependent UAV power consumption model."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass
class PowerModelConfig:
    """Configuration for the simplified speed-dependent UAV power model."""

    p_hover_w: float = 100.0
    k_v: float = 0.8

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> PowerModelConfig:
        power_cfg = cfg.get("power_model", cfg)
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in power_cfg.items() if k in valid_fields and v is not None}
        return cls(**filtered)


class UAVPowerModel:
    """Computes UAV electrical power draw P(v) = P_hover + k_v * v^2 and step energy."""

    def __init__(self, config: PowerModelConfig | dict[str, Any] | None = None) -> None:
        if config is None:
            self.config = PowerModelConfig()
        elif isinstance(config, PowerModelConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = PowerModelConfig.from_dict(config)
        else:
            raise TypeError(f"Expected PowerModelConfig, dict, or None; got {type(config).__name__}")

        if self.config.p_hover_w < 0 or self.config.k_v < 0:
            raise ValueError("p_hover_w and k_v must be non-negative.")

    def compute_power(self, speed_mps: float) -> float:
        """Compute instantaneous UAV power demand (W) at airspeed ``speed_mps``."""
        v = float(speed_mps)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"speed_mps must be finite and >= 0, got {speed_mps}")
        return float(self.config.p_hover_w + self.config.k_v * (v ** 2))

    def compute_step_energy_wh(self, speed_mps: float, dt_seconds: float) -> float:
        """Compute energy consumed (Wh) during a timestep ``dt_seconds`` at ``speed_mps``."""
        dt = float(dt_seconds)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt_seconds must be finite and > 0, got {dt_seconds}")
        power_w = self.compute_power(speed_mps)
        return float(power_w * dt / 3600.0)

    def energy_per_distance(self, speed_mps: float) -> float:
        """Compute energy per unit distance P(v) / v in Joules per meter (J/m)."""
        v = float(speed_mps)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"speed_mps must be finite and > 0 for energy_per_distance, got {speed_mps}")
        return float(self.compute_power(v) / v)
