"""Proximal Policy Optimization (PPO) agent wrapper using Stable-Baselines3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from uav_battery_rl.algorithms.networks import build_policy_kwargs


@dataclass
class PPOConfig:
    """Hyperparameters for the Stable-Baselines3 PPO agent."""

    policy: str = "MlpPolicy"
    learning_rate: float = 0.0003
    discount_factor: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    n_steps: int = 512
    batch_size: int = 64
    n_epochs: int = 10
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    total_timesteps: int = 60000
    hidden_layers: list[int] = field(default_factory=lambda: [64, 64])
    device: str = "auto"

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> PPOConfig:
        algo_cfg = cfg.get("algorithm", cfg)
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in algo_cfg.items() if k in valid_fields and v is not None}
        return cls(**filtered)


class PPOAgent:
    """Wrapper around Stable-Baselines3 ``PPO`` with unified project interface."""

    def __init__(
        self,
        env: gym.Env | None = None,
        config: PPOConfig | dict[str, Any] | None = None,
        seed: int = 0,
        model: PPO | None = None,
    ) -> None:
        if config is None:
            self.config = PPOConfig()
        elif isinstance(config, PPOConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = PPOConfig.from_dict(config)
        else:
            raise TypeError(f"Expected PPOConfig, dict, or None; got {type(config).__name__}")

        self.seed = int(seed)
        if model is not None:
            self.model = model
        else:
            if env is None:
                raise ValueError("An environment must be provided when creating a new PPOAgent.")
            c = self.config
            self.model = PPO(
                policy=c.policy,
                env=env,
                learning_rate=c.learning_rate,
                n_steps=c.n_steps,
                batch_size=c.batch_size,
                n_epochs=c.n_epochs,
                gamma=c.discount_factor,
                gae_lambda=c.gae_lambda,
                clip_range=c.clip_range,
                ent_coef=c.ent_coef,
                vf_coef=c.vf_coef,
                max_grad_norm=c.max_grad_norm,
                policy_kwargs=build_policy_kwargs(c.hidden_layers, activation="tanh"),
                seed=self.seed,
                device=c.device,
                verbose=0,
            )

    def train(
        self,
        total_timesteps: int | None = None,
        callback: Any | None = None,
    ) -> PPOAgent:
        """Train the PPO model for ``total_timesteps`` environment steps."""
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
        """Save the underlying SB3 PPO model to disk."""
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
    ) -> PPOAgent:
        """Load a saved SB3 PPO model."""
        source = Path(path)
        if not source.is_file() and source.with_suffix(".zip").is_file():
            source = source.with_suffix(".zip")
        if not source.is_file():
            raise FileNotFoundError(f"PPO model file not found: {source}")
        sb3_model = PPO.load(str(source), env=env, device=device)
        return cls(env=env, model=sb3_model)
