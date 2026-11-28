"""Deep Q-Network (DQN) agent wrapper using Stable-Baselines3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

from uav_battery_rl.algorithms.networks import build_policy_kwargs


@dataclass
class DQNConfig:
    """Hyperparameters for the Stable-Baselines3 DQN agent."""

    policy: str = "MlpPolicy"
    learning_rate: float = 0.0005
    discount_factor: float = 0.99
    batch_size: int = 64
    buffer_size: int = 20000
    learning_starts: int = 500
    target_update_interval: int = 500
    train_freq: int = 4
    gradient_steps: int = 1
    exploration_fraction: float = 0.3
    exploration_initial_eps: float = 1.0
    exploration_final_eps: float = 0.05
    total_timesteps: int = 60000
    hidden_layers: list[int] = field(default_factory=lambda: [64, 64])
    device: str = "auto"

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> DQNConfig:
        algo_cfg = cfg.get("algorithm", cfg)
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in algo_cfg.items() if k in valid_fields and v is not None}
        return cls(**filtered)


class DQNAgent:
    """Wrapper around Stable-Baselines3 ``DQN`` with unified project interface."""

    def __init__(
        self,
        env: gym.Env | None = None,
        config: DQNConfig | dict[str, Any] | None = None,
        seed: int = 0,
        model: DQN | None = None,
    ) -> None:
        if config is None:
            self.config = DQNConfig()
        elif isinstance(config, DQNConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = DQNConfig.from_dict(config)
        else:
            raise TypeError(f"Expected DQNConfig, dict, or None; got {type(config).__name__}")

        self.seed = int(seed)
        if model is not None:
            self.model = model
        else:
            if env is None:
                raise ValueError("An environment must be provided when creating a new DQNAgent.")
            c = self.config
            self.model = DQN(
                policy=c.policy,
                env=env,
                learning_rate=c.learning_rate,
                buffer_size=c.buffer_size,
                learning_starts=c.learning_starts,
                batch_size=c.batch_size,
                gamma=c.discount_factor,
                train_freq=c.train_freq,
                gradient_steps=c.gradient_steps,
                target_update_interval=c.target_update_interval,
                exploration_fraction=c.exploration_fraction,
                exploration_initial_eps=c.exploration_initial_eps,
                exploration_final_eps=c.exploration_final_eps,
                policy_kwargs=build_policy_kwargs(c.hidden_layers),
                seed=self.seed,
                device=c.device,
                verbose=0,
            )

    def train(
        self,
        total_timesteps: int | None = None,
        callback: Any | None = None,
    ) -> DQNAgent:
        """Train the DQN model for ``total_timesteps`` environment steps."""
        steps = int(total_timesteps if total_timesteps is not None else self.config.total_timesteps)
        self.model.learn(total_timesteps=steps, callback=callback, progress_bar=False)
        return self

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[int, Any]:
        """Predict an action from ``observation``."""
        action, state = self.model.predict(observation, deterministic=deterministic)
        return int(np.asarray(action).item()), state

    def save(self, path: str | Path) -> Path:
        """Save the underlying SB3 DQN model to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(target))
        return target if target.suffix == ".zip" else target.with_suffix(".zip")

    @classmethod
    def load(
        cls,
        path: str | Path,
        env: gym.Env | None = None,
        device: str = "auto",
    ) -> DQNAgent:
        """Load a saved SB3 DQN model."""
        source = Path(path)
        if not source.is_file() and source.with_suffix(".zip").is_file():
            source = source.with_suffix(".zip")
        if not source.is_file():
            raise FileNotFoundError(f"DQN model file not found: {source}")
        sb3_model = DQN.load(str(source), env=env, device=device)
        return cls(env=env, model=sb3_model)
