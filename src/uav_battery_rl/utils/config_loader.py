"""YAML configuration loading, validation, and saving utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the repository root directory containing ``configs/`` and ``src/``."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "configs").is_dir() and (parent / "src").is_dir():
            return parent
    return current.parents[3]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a Python dictionary."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of YAML file {file_path}, got {type(data).__name__}")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    """Save a dictionary to a YAML file, creating parent directories if needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, default_flow_style=False)
    return file_path


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overrides`` into a copy of ``base``."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(
    config_dir: str | Path | None = None,
    algorithm: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load project YAML configurations into a unified configuration dictionary.

    Args:
        config_dir: Path to the ``configs/`` directory. Defaults to ``<project_root>/configs``.
        algorithm: Optional algorithm name (``"q_learning"``, ``"dqn"``, or ``"ppo"``)
            whose YAML file under ``configs/algorithms/`` will also be loaded.
        overrides: Optional nested dictionary of configuration overrides.

    Returns:
        Unified dictionary containing ``environment``, ``power_model``, ``battery``,
        ``reward``, ``experiment``, and optionally ``algorithm``.
    """
    cfg_root = Path(config_dir) if config_dir is not None else get_project_root() / "configs"

    merged: dict[str, Any] = {}
    for filename in ("environment.yaml", "battery.yaml", "reward.yaml", "experiment.yaml"):
        section = load_yaml(cfg_root / filename)
        merged = deep_merge(merged, section)

    if algorithm is not None:
        algo_key = algorithm.lower().strip()
        algo_file = cfg_root / "algorithms" / f"{algo_key}.yaml"
        merged = deep_merge(merged, load_yaml(algo_file))

    if overrides:
        merged = deep_merge(merged, overrides)

    return merged
