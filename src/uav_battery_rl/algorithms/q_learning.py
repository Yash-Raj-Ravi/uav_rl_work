"""Custom Tabular Q-Learning agent with state discretization for UAV speed control."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np


@dataclass
class QLearningConfig:
    """Hyperparameters and discretization settings for Tabular Q-Learning."""

    learning_rate: float = 0.1
    discount_factor: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.999
    num_episodes: int = 3500
    state_discretization_bins: list[int] = field(default_factory=lambda: [5, 5, 5, 3, 5, 5, 5])
    custom_bin_edges: list[list[float]] | None = None
    log_interval_episodes: int = 100

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> QLearningConfig:
        algo_cfg = cfg.get("algorithm", cfg)
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in algo_cfg.items() if k in valid_fields and v is not None}
        return cls(**filtered)


class TabularQLearningAgent:
    """Tabular Q-Learning agent with uniform or non-uniform state discretization over [0, 1]^7."""

    def __init__(
        self,
        num_actions: int = 3,
        config: QLearningConfig | dict[str, Any] | None = None,
        seed: int = 0,
    ) -> None:
        if config is None:
            self.config = QLearningConfig()
        elif isinstance(config, QLearningConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = QLearningConfig.from_dict(config)
        else:
            raise TypeError(f"Expected QLearningConfig, dict, or None; got {type(config).__name__}")

        self.num_actions = int(num_actions)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        if self.config.custom_bin_edges is not None:
            if len(self.config.custom_bin_edges) != 7:
                raise ValueError(
                    f"Expected 7 custom_bin_edges lists, got {len(self.config.custom_bin_edges)}"
                )
            self.bin_edges: list[np.ndarray] = []
            for dim_idx, edges in enumerate(self.config.custom_bin_edges):
                arr = np.asarray(edges, dtype=np.float64)
                if arr.ndim != 1 or len(arr) < 1 or np.any(np.diff(arr) <= 0.0):
                    raise ValueError(f"custom_bin_edges[{dim_idx}] must be strictly increasing and non-empty.")
                self.bin_edges.append(arr)
            self.bins = tuple(len(e) + 1 for e in self.bin_edges)
        else:
            if len(self.config.state_discretization_bins) != 7:
                raise ValueError(
                    f"Expected 7 discretization bin counts, got {len(self.config.state_discretization_bins)}"
                )
            if any(b < 2 for b in self.config.state_discretization_bins):
                raise ValueError("Each state dimension must have at least 2 discretization bins.")
            self.bins = tuple(int(b) for b in self.config.state_discretization_bins)
            self.bin_edges = [
                np.linspace(0.0, 1.0, b + 1)[1:-1] for b in self.bins
            ]

        self.q_table = np.zeros((*self.bins, self.num_actions), dtype=np.float64)
        self.epsilon: float = float(self.config.epsilon_start)

    def discretize(self, observation: np.ndarray) -> tuple[int, ...]:
        """Map a 7D continuous observation in [0, 1] to a discrete bin index tuple."""
        obs = np.clip(np.asarray(observation, dtype=np.float32), 0.0, 1.0)
        if obs.shape != (7,):
            raise ValueError(f"Expected observation of shape (7,), got {obs.shape}")
        indices = tuple(
            int(np.clip(np.digitize(obs[i], self.bin_edges[i], right=False), 0, self.bins[i] - 1))
            for i in range(7)
        )
        return indices

    def select_action(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """Select an action using epsilon-greedy (or greedy when deterministic=True)."""
        if (not deterministic) and (self.rng.random() < self.epsilon):
            return int(self.rng.integers(0, self.num_actions))
        state = self.discretize(observation)
        return int(np.argmax(self.q_table[state]))

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[int, Any]:
        """SB3/evaluator-compatible action prediction interface."""
        return self.select_action(observation, deterministic=deterministic), None

    def update(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> float:
        """Perform a single tabular Q-learning TD update and return TD error."""
        state = self.discretize(observation)
        next_state = self.discretize(next_observation)
        best_next_q = 0.0 if terminated else float(np.max(self.q_table[next_state]))
        td_target = float(reward) + self.config.discount_factor * best_next_q
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.config.learning_rate * td_error
        return float(td_error)

    def decay_epsilon(self) -> None:
        """Decay exploration rate down to ``epsilon_end``."""
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)

    def train(
        self,
        env: gym.Env,
        num_episodes: int | None = None,
        progress_callback: Any | None = None,
    ) -> dict[str, list[Any]]:
        """Train the Q-table over ``num_episodes`` episodes on ``env``."""
        episodes = int(num_episodes if num_episodes is not None else self.config.num_episodes)
        history: dict[str, list[Any]] = {
            "episode": [],
            "episode_reward": [],
            "episode_length": [],
            "total_energy_wh": [],
            "final_soc": [],
            "mission_success": [],
            "epsilon": [],
        }

        for ep in range(episodes):
            obs, info = env.reset(seed=self.seed + ep)
            done = False
            ep_reward = 0.0
            ep_steps = 0

            while not done:
                action = self.select_action(obs, deterministic=False)
                next_obs, reward, terminated, truncated, info = env.step(action)
                self.update(obs, action, float(reward), next_obs, terminated=terminated)
                obs = next_obs
                ep_reward += float(reward)
                ep_steps += 1
                done = terminated or truncated

            self.decay_epsilon()

            history["episode"].append(ep + 1)
            history["episode_reward"].append(ep_reward)
            history["episode_length"].append(ep_steps)
            history["total_energy_wh"].append(float(info.get("total_energy_wh", 0.0)))
            history["final_soc"].append(float(info.get("soc", 0.0)))
            history["mission_success"].append(bool(info.get("mission_success", False)))
            history["epsilon"].append(float(self.epsilon))

            if progress_callback is not None:
                progress_callback(ep + 1, episodes, history)

        return history

    def save(self, path: str | Path) -> Path:
        """Save Q-table, discretization bin edges, and configuration to ``.npz``."""
        target = Path(path)
        if target.suffix != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)

        metadata = {
            "num_actions": self.num_actions,
            "seed": self.seed,
            "epsilon": self.epsilon,
            "config": asdict(self.config),
        }
        save_dict: dict[str, Any] = {
            "q_table": self.q_table,
            "bins": np.asarray(self.bins, dtype=np.int32),
            "metadata_json": np.asarray(json.dumps(metadata)),
        }
        for idx, edges in enumerate(self.bin_edges):
            save_dict[f"edges_{idx}"] = edges

        np.savez(target, **save_dict)
        return target

    @classmethod
    def load(cls, path: str | Path) -> TabularQLearningAgent:
        """Load a saved ``TabularQLearningAgent`` including bin edges and config."""
        source = Path(path)
        if not source.is_file() and source.with_suffix(".npz").is_file():
            source = source.with_suffix(".npz")
        if not source.is_file():
            raise FileNotFoundError(f"Q-learning model file not found: {source}")

        with np.load(source, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            config = QLearningConfig.from_dict(metadata["config"])
            agent = cls(
                num_actions=int(metadata["num_actions"]),
                config=config,
                seed=int(metadata["seed"]),
            )
            agent.q_table = np.array(data["q_table"], dtype=np.float64)
            agent.epsilon = float(metadata.get("epsilon", config.epsilon_end))
            agent.bins = tuple(int(x) for x in data["bins"])
            agent.bin_edges = [np.array(data[f"edges_{i}"], dtype=np.float64) for i in range(7)]
        return agent
