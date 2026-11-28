"""Advanced 6S LiPo battery model for autonomous UAV simulation.

Incorporates:
- Coulomb-counting State of Charge (SoC)
- Nonlinear Open Circuit Voltage (OCV) pack curve
- Peukert effective-current correction
- First-order 1-RC Thevenin equivalent circuit polarization dynamics
- Lumped thermal heating/cooling dynamics
- Temperature-dependent effective capacity
- Cumulative degradation stress indicator
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


class BatteryError(Exception):
    """Base exception for battery model errors."""


class InfeasiblePowerError(BatteryError):
    """Raised when requested electrical power exceeds what the battery can supply."""


class BatteryDepletedError(BatteryError):
    """Raised when power is requested from a fully depleted battery."""


@dataclass
class BatteryConfig:
    """Configuration parameters for the 6S LiPo battery model."""

    battery_type: str = "6S LiPo"
    num_cells: int = 6
    nominal_capacity_ah: float = 5.0
    initial_soc: float = 1.0
    min_soc: float = 0.0
    cutoff_voltage_v: float = 18.0
    ambient_temp_c: float = 25.0
    initial_temp_c: float = 25.0
    temp_min_norm_c: float = 0.0
    temp_max_norm_c: float = 80.0
    max_safe_temp_c: float = 60.0

    # OCV(SoC) = num_cells * [ocv_a + ocv_b * SoC - ocv_c * exp(-ocv_k * SoC)]
    ocv_a: float = 3.3
    ocv_b: float = 0.9
    ocv_c: float = 0.3
    ocv_k: float = 20.0

    # Peukert correction
    peukert_exponent: float = 1.15
    peukert_ref_current_a: float = 5.0

    # 1-RC Thevenin equivalent circuit
    r0_ohm: float = 0.03
    r1_ohm: float = 0.015
    c1_farad: float = 2000.0

    # Thermal dynamics
    thermal_capacitance_j_per_c: float = 300.0
    thermal_conductance_w_per_c: float = 2.0

    # Temperature-dependent capacity
    temp_capacity_alpha: float = 0.005
    temp_capacity_ref_c: float = 20.0

    # Feature switches
    use_peukert: bool = True
    use_rc: bool = True
    use_thermal: bool = True
    use_temp_capacity: bool = True
    use_degradation: bool = True

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> BatteryConfig:
        """Build a ``BatteryConfig`` from a configuration dictionary."""
        battery_cfg = cfg.get("battery", cfg)
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in battery_cfg.items() if k in valid_fields and v is not None}
        return cls(**filtered)


class BatteryModel:
    """Electro-thermal and degradation-aware LiPo battery simulator."""

    def __init__(self, config: BatteryConfig | dict[str, Any] | None = None) -> None:
        if config is None:
            self.config = BatteryConfig()
        elif isinstance(config, BatteryConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = BatteryConfig.from_dict(config)
        else:
            raise TypeError(f"Expected BatteryConfig, dict, or None; got {type(config).__name__}")

        self._validate_config()
        self.soc: float = self.config.initial_soc
        self.v1: float = 0.0
        self.temp: float = self.config.initial_temp_c
        self.stress: float = 0.0
        self.total_energy_wh: float = 0.0
        self.last_current: float = 0.0
        self.last_voltage: float = self.compute_ocv(self.soc)

    def _validate_config(self) -> None:
        c = self.config
        if c.num_cells <= 0:
            raise ValueError("num_cells must be positive.")
        if c.nominal_capacity_ah <= 0:
            raise ValueError("nominal_capacity_ah must be positive.")
        if not (0.0 <= c.min_soc <= c.initial_soc <= 1.0):
            raise ValueError("Require 0.0 <= min_soc <= initial_soc <= 1.0.")
        if c.r0_ohm < 0 or c.r1_ohm <= 0 or c.c1_farad <= 0:
            raise ValueError("Require r0_ohm >= 0, r1_ohm > 0, and c1_farad > 0.")
        if c.thermal_capacitance_j_per_c <= 0 or c.thermal_conductance_w_per_c <= 0:
            raise ValueError("Thermal capacitance and conductance must be positive.")
        if c.peukert_ref_current_a <= 0 or c.peukert_exponent < 1.0:
            raise ValueError("Require peukert_ref_current_a > 0 and peukert_exponent >= 1.0.")

    def reset(
        self,
        initial_soc: float | None = None,
        initial_temp: float | None = None,
    ) -> dict[str, Any]:
        """Reset battery states to initial conditions and return initial telemetry."""
        soc_val = self.config.initial_soc if initial_soc is None else float(initial_soc)
        temp_val = self.config.initial_temp_c if initial_temp is None else float(initial_temp)
        if not math.isfinite(soc_val) or not (0.0 <= soc_val <= 1.0):
            raise ValueError(f"initial_soc must be in [0, 1], got {soc_val}")
        if not math.isfinite(temp_val):
            raise ValueError(f"initial_temp must be finite, got {temp_val}")

        self.soc = soc_val
        self.v1 = 0.0
        self.temp = temp_val
        self.stress = 0.0
        self.total_energy_wh = 0.0
        ocv = self.compute_ocv(self.soc)
        self.last_current = 0.0
        self.last_voltage = ocv
        return {
            "soc": self.soc,
            "voltage": ocv,
            "current": 0.0,
            "temp": self.temp,
            "stress": self.stress,
            "energy_wh": 0.0,
            "total_energy_wh": 0.0,
            "ocv": ocv,
            "v1": self.v1,
            "i_eff": 0.0,
            "q_eff_ah": self.compute_effective_capacity(self.temp),
            "depleted": self.soc <= self.config.min_soc,
            "cutoff_reached": ocv <= self.config.cutoff_voltage_v,
        }

    def compute_ocv(self, soc: float | None = None) -> float:
        """Compute pack Open Circuit Voltage (V) as a function of SoC in [0, 1]."""
        s = self.soc if soc is None else float(soc)
        s_clamped = max(0.0, min(1.0, s))
        c = self.config
        cell_ocv = c.ocv_a + c.ocv_b * s_clamped - c.ocv_c * math.exp(-c.ocv_k * s_clamped)
        return float(c.num_cells * cell_ocv)

    def compute_effective_capacity(self, temp_c: float | None = None) -> float:
        """Compute temperature-adjusted effective capacity Q(T) in Ah."""
        t = self.temp if temp_c is None else float(temp_c)
        c = self.config
        if not c.use_temp_capacity:
            return float(c.nominal_capacity_ah)
        factor = 1.0 - c.temp_capacity_alpha * max(0.0, c.temp_capacity_ref_c - t)
        q_eff = c.nominal_capacity_ah * factor
        if not math.isfinite(q_eff) or q_eff <= 0.0:
            raise BatteryError(f"Non-positive effective capacity Q(T)={q_eff:.4f} Ah at T={t:.2f} C.")
        return float(q_eff)

    def max_deliverable_power(self) -> float:
        """Return instantaneous maximum electrical power (W) deliverable before voltage collapse."""
        ocv = self.compute_ocv(self.soc)
        v_eff = ocv - (self.v1 if self.config.use_rc else 0.0)
        if v_eff <= 0.0:
            return 0.0
        if self.config.r0_ohm == 0.0:
            return float("inf")
        return float((v_eff * v_eff) / (4.0 * self.config.r0_ohm))

    def step(
        self,
        power_W: float,
        dt: float,
        T_amb: float | None = None,
    ) -> dict[str, Any]:
        """Advance the battery model by ``dt`` seconds under constant power demand ``power_W``.

        Measurement timing convention:
            ``current`` and ``voltage`` (terminal voltage) are solved simultaneously at the
            electrical sample instant at the start of ``[t, t + dt]`` using ``SoC(t)`` and
            ``V1(t)``, ensuring ``voltage * current == power_W``. Dynamic states (``soc``,
            ``v1``, ``temp``, and ``stress``) are then integrated over ``dt`` and returned
            as the post-step states at ``t + dt``.

        Raises:
            ValueError: If ``power_W`` is negative/non-finite or ``dt`` is non-positive/non-finite
                or ``T_amb`` is non-finite.
            BatteryDepletedError: If positive power is requested when SoC is already at ``min_soc``.
            InfeasiblePowerError: If requested power cannot be delivered or results in non-positive
                terminal voltage.
        """
        if not isinstance(power_W, (int, float)) or not math.isfinite(float(power_W)) or power_W < 0.0:
            raise ValueError(f"power_W must be finite and >= 0, got {power_W}")
        if not isinstance(dt, (int, float)) or not math.isfinite(float(dt)) or dt <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt}")

        power = float(power_W)
        step_dt = float(dt)
        t_amb = self.config.ambient_temp_c if T_amb is None else float(T_amb)
        if not math.isfinite(t_amb):
            raise ValueError(f"T_amb must be finite, got {t_amb}")

        if self.soc <= self.config.min_soc and power > 0.0:
            raise BatteryDepletedError("Cannot draw positive power from a fully depleted battery.")

        c = self.config
        ocv = self.compute_ocv(self.soc)
        v_rc = self.v1 if c.use_rc else 0.0
        v_eff = ocv - v_rc

        if not math.isfinite(v_eff) or v_eff <= 0.0:
            raise InfeasiblePowerError(
                f"Effective open-circuit voltage ({v_eff:.3f} V) is non-positive."
            )

        if power == 0.0:
            current = 0.0
            voltage = v_eff
        elif c.r0_ohm == 0.0:
            current = power / v_eff
            voltage = v_eff
        else:
            discriminant = v_eff * v_eff - 4.0 * c.r0_ohm * power
            if discriminant < 0.0:
                p_max = (v_eff * v_eff) / (4.0 * c.r0_ohm)
                raise InfeasiblePowerError(
                    f"Requested power {power:.2f} W exceeds maximum deliverable power {p_max:.2f} W."
                )
            current = (v_eff - math.sqrt(discriminant)) / (2.0 * c.r0_ohm)
            voltage = v_eff - current * c.r0_ohm

        if not math.isfinite(current) or not math.isfinite(voltage) or voltage <= 0.0:
            raise InfeasiblePowerError(
                f"Invalid electrical operating point: V_terminal={voltage:.3f} V, I={current:.3f} A."
            )

        q_eff = self.compute_effective_capacity(self.temp)

        if c.use_peukert and current > 0.0:
            i_eff = current * ((current / c.peukert_ref_current_a) ** (c.peukert_exponent - 1.0))
        else:
            i_eff = current

        soc_next = self.soc - (i_eff * step_dt) / (3600.0 * q_eff)
        if not math.isfinite(soc_next):
            raise BatteryError("Numerical instability encountered during SoC integration.")
        depleted = soc_next <= c.min_soc
        self.soc = float(max(c.min_soc, min(1.0, soc_next)))

        if c.use_rc:
            tau_rc = c.r1_ohm * c.c1_farad
            exp_rc = math.exp(-step_dt / tau_rc)
            v1_next = self.v1 * exp_rc + current * c.r1_ohm * (1.0 - exp_rc)
            if not math.isfinite(v1_next):
                raise BatteryError("Numerical instability encountered during RC integration.")
            self.v1 = float(v1_next)
        else:
            self.v1 = 0.0

        if c.use_thermal:
            tau_th = c.thermal_capacitance_j_per_c / c.thermal_conductance_w_per_c
            t_inf = t_amb + (current * current * c.r0_ohm) / c.thermal_conductance_w_per_c
            exp_th = math.exp(-step_dt / tau_th)
            temp_next = t_inf + (self.temp - t_inf) * exp_th
            if not math.isfinite(temp_next):
                raise BatteryError("Numerical instability encountered during thermal integration.")
            self.temp = float(temp_next)

        if c.use_degradation:
            stress_next = self.stress + ((current / c.nominal_capacity_ah) ** 2) * step_dt
            if not math.isfinite(stress_next):
                raise BatteryError("Numerical instability encountered during degradation update.")
            self.stress = float(stress_next)

        energy_wh = float(power * step_dt / 3600.0)
        self.total_energy_wh += energy_wh
        self.last_current = float(current)
        self.last_voltage = float(voltage)

        cutoff_reached = voltage <= c.cutoff_voltage_v

        return {
            "soc": self.soc,
            "voltage": float(voltage),
            "current": float(current),
            "temp": self.temp,
            "stress": self.stress,
            "energy_wh": energy_wh,
            "total_energy_wh": self.total_energy_wh,
            "ocv": float(ocv),
            "v1": self.v1,
            "i_eff": float(i_eff),
            "q_eff_ah": float(q_eff),
            "depleted": bool(depleted),
            "cutoff_reached": bool(cutoff_reached),
        }
