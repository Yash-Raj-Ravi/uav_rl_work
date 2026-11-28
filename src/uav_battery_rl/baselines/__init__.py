"""Rule-based baseline policies for UAV speed selection."""

from uav_battery_rl.baselines.energy_efficient import EnergyEfficientBaseline
from uav_battery_rl.baselines.fixed_speed import FixedSpeedBaseline

__all__ = [
    "EnergyEfficientBaseline",
    "FixedSpeedBaseline",
]
