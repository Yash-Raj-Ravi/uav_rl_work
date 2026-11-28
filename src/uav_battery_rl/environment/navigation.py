"""2D UAV waypoint generation, kinematics, and sequential mission navigation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass
class NavigationConfig:
    """Configuration parameters for 2D UAV waypoint navigation."""

    arena_width_m: float = 500.0
    arena_height_m: float = 500.0
    home_x_m: float = 0.0
    home_y_m: float = 0.0
    num_waypoints: int = 4
    waypoint_margin_m: float = 25.0
    min_waypoint_separation_m: float = 50.0
    waypoint_tolerance_m: float = 1.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> NavigationConfig:
        env_cfg = cfg.get("environment", cfg)
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in env_cfg.items() if k in valid_fields and v is not None}
        return cls(**filtered)


class WaypointNavigator:
    """Manages 2D UAV position, sequential 4-waypoint routing, and return-to-home."""

    def __init__(self, config: NavigationConfig | dict[str, Any] | None = None) -> None:
        if config is None:
            self.config = NavigationConfig()
        elif isinstance(config, NavigationConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = NavigationConfig.from_dict(config)
        else:
            raise TypeError(f"Expected NavigationConfig, dict, or None; got {type(config).__name__}")

        self.home = np.array([self.config.home_x_m, self.config.home_y_m], dtype=np.float64)
        self.max_distance = float(math.hypot(self.config.arena_width_m, self.config.arena_height_m))
        self.position = self.home.copy()
        self.waypoints: np.ndarray = np.zeros((self.config.num_waypoints, 2), dtype=np.float64)
        self.active_waypoint_idx: int = 0
        self.returning_home: bool = False
        self.mission_completed: bool = False
        self.layout_mode: str = "random"

    def reset(
        self,
        rng: np.random.Generator | None = None,
        layout_mode: str = "random",
    ) -> None:
        """Reset UAV to home and generate reproducible waypoints for ``layout_mode``."""
        generator = rng if rng is not None else np.random.default_rng()
        self.position = self.home.copy()
        self.layout_mode = str(layout_mode)
        self.waypoints = self._generate_waypoints(generator, layout_mode=self.layout_mode)
        self.active_waypoint_idx = 0
        self.returning_home = False
        self.mission_completed = False

    def total_planned_distance_m(self) -> float:
        """Return total straight-line tour distance Home -> WP1..4 -> Home in meters."""
        pts = [self.home] + [self.waypoints[i] for i in range(len(self.waypoints))] + [self.home]
        return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))

    def _generate_waypoints(
        self,
        rng: np.random.Generator,
        layout_mode: str = "random",
    ) -> np.ndarray:
        c = self.config
        x_low = min(c.waypoint_margin_m, c.arena_width_m * 0.25)
        x_high = max(c.arena_width_m - c.waypoint_margin_m, c.arena_width_m * 0.75)
        y_low = min(c.waypoint_margin_m, c.arena_height_m * 0.25)
        y_high = max(c.arena_height_m - c.waypoint_margin_m, c.arena_height_m * 0.75)

        mode = layout_mode.lower().strip()
        if mode == "short":
            x_high = min(x_high, max(x_low + 40.0, c.arena_width_m * 0.48))
            y_high = min(y_high, max(y_low + 40.0, c.arena_height_m * 0.48))
        elif mode == "long" and c.num_waypoints == 4:
            # Alternating corner-spanning tour inside the 500x500 arena (~2,600-3,050 m)
            corners = np.array(
                [
                    [x_high, y_high],
                    [x_low, y_high],
                    [x_high, y_low],
                    [x_low, y_high],
                ],
                dtype=np.float64,
            )
            if rng.random() < 0.5:
                corners = corners[:, ::-1].copy()
            jitter_x = rng.uniform(-35.0, 35.0, size=(4, 1))
            jitter_y = rng.uniform(-35.0, 35.0, size=(4, 1))
            pts = np.hstack([corners[:, :1] + jitter_x, corners[:, 1:] + jitter_y])
            pts[:, 0] = np.clip(pts[:, 0], x_low, x_high)
            pts[:, 1] = np.clip(pts[:, 1], y_low, y_high)
            return pts
        elif mode != "random":
            raise ValueError(f"Unsupported layout_mode '{layout_mode}'; use 'random', 'short', or 'long'.")

        points: list[np.ndarray] = []
        attempts = 0
        while len(points) < c.num_waypoints and attempts < 500:
            attempts += 1
            candidate = np.array(
                [rng.uniform(x_low, x_high), rng.uniform(y_low, y_high)],
                dtype=np.float64,
            )
            if np.linalg.norm(candidate - self.home) < c.min_waypoint_separation_m:
                continue
            if any(np.linalg.norm(candidate - pt) < c.min_waypoint_separation_m for pt in points):
                continue
            points.append(candidate)

        while len(points) < c.num_waypoints:
            points.append(
                np.array(
                    [rng.uniform(x_low, x_high), rng.uniform(y_low, y_high)],
                    dtype=np.float64,
                )
            )
        return np.vstack(points)

    @property
    def active_target(self) -> np.ndarray:
        """Return coordinates of the current target (active waypoint or home)."""
        if self.returning_home or self.active_waypoint_idx >= self.config.num_waypoints:
            return self.home.copy()
        return self.waypoints[self.active_waypoint_idx].copy()

    @property
    def remaining_waypoints(self) -> int:
        """Return number of unvisited waypoints (0 during return-home phase)."""
        if self.returning_home:
            return 0
        return max(0, self.config.num_waypoints - self.active_waypoint_idx)

    @property
    def waypoints_completed(self) -> int:
        """Return number of waypoints visited so far."""
        return min(self.config.num_waypoints, self.active_waypoint_idx)

    def distance_to_target(self) -> float:
        """Return Euclidean distance (m) from UAV position to the active target."""
        return float(np.linalg.norm(self.active_target - self.position))

    def distance_to_home(self) -> float:
        """Return Euclidean distance (m) from UAV position to home."""
        return float(np.linalg.norm(self.home - self.position))

    def step(self, speed_mps: float, dt_seconds: float) -> dict[str, Any]:
        """Move UAV toward the active target without overshooting it.

        Returns movement telemetry including progress toward the step's target,
        whether a waypoint was reached, and whether safe landing at home occurred.
        """
        v = float(speed_mps)
        dt = float(dt_seconds)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"speed_mps must be finite and >= 0, got {speed_mps}")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt_seconds must be finite and > 0, got {dt_seconds}")

        if self.mission_completed:
            return {
                "prev_dist_to_step_target": 0.0,
                "new_dist_to_step_target": 0.0,
                "distance_moved_m": 0.0,
                "waypoint_reached": False,
                "landed_home": True,
                "returning_home": True,
            }

        target = self.active_target
        delta = target - self.position
        dist_before = float(np.linalg.norm(delta))
        max_step_dist = v * dt

        waypoint_reached = False
        landed_home = False

        if dist_before <= self.config.waypoint_tolerance_m or max_step_dist >= dist_before:
            # Stop exactly at the target rather than overshooting
            distance_moved = dist_before
            self.position = target.copy()
            dist_after_on_step_target = 0.0

            if not self.returning_home:
                waypoint_reached = True
                self.active_waypoint_idx += 1
                if self.active_waypoint_idx >= self.config.num_waypoints:
                    self.returning_home = True
            else:
                landed_home = True
                self.mission_completed = True
        else:
            direction = delta / dist_before
            distance_moved = max_step_dist
            self.position = self.position + direction * max_step_dist
            dist_after_on_step_target = float(np.linalg.norm(target - self.position))

        return {
            "prev_dist_to_step_target": dist_before,
            "new_dist_to_step_target": dist_after_on_step_target,
            "distance_moved_m": float(distance_moved),
            "waypoint_reached": waypoint_reached,
            "landed_home": landed_home,
            "returning_home": self.returning_home,
        }
