"""Neural network configuration helpers for DQN and PPO policies."""

from __future__ import annotations

from typing import Any

import torch.nn as nn


ACTIVATION_MAP: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "elu": nn.ELU,
}


def build_policy_kwargs(
    hidden_layers: list[int] | tuple[int, ...] | None = None,
    activation: str = "relu",
) -> dict[str, Any]:
    """Build Stable-Baselines3 ``policy_kwargs`` with a compact MLP architecture."""
    layers = list(hidden_layers) if hidden_layers else [64, 64]
    act_key = activation.lower().strip()
    if act_key not in ACTIVATION_MAP:
        raise ValueError(f"Unsupported activation '{activation}'; choose from {list(ACTIVATION_MAP)}")
    return {
        "net_arch": layers,
        "activation_fn": ACTIVATION_MAP[act_key],
    }
