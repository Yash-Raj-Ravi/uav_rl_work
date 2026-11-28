"""Training pipelines and shared SB3 callback for UAV Battery RL."""

from __future__ import annotations

from typing import Any

from stable_baselines3.common.callbacks import BaseCallback


class EpisodeMetricsCallback(BaseCallback):
    """Records episode-level metrics during Stable-Baselines3 training."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.history: dict[str, list[Any]] = {
            "episode": [],
            "timestep": [],
            "episode_reward": [],
            "episode_length": [],
            "total_energy_wh": [],
            "final_soc": [],
            "mission_success": [],
        }
        self._episode_count = 0

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is not None and infos is not None:
            for done, info in zip(dones, infos):
                if done:
                    self._episode_count += 1
                    self.history["episode"].append(self._episode_count)
                    self.history["timestep"].append(int(self.num_timesteps))
                    self.history["episode_reward"].append(float(info.get("episode_reward", 0.0)))
                    self.history["episode_length"].append(int(info.get("step_count", 0)))
                    self.history["total_energy_wh"].append(float(info.get("total_energy_wh", 0.0)))
                    self.history["final_soc"].append(float(info.get("soc", 0.0)))
                    self.history["mission_success"].append(bool(info.get("mission_success", False)))
        return True
