"""Learnable attention over graph wavelet coefficients -- paper Sec. 3.1.

Standard graph wavelet transforms combine coefficients with fixed, uniform
weights.  Neurospectrum instead learns weights ``alpha_{l,j}`` that modulate the
contribution of the coefficient at node ``l`` and scale ``j``::

    S~_k(X(t_i)) = { alpha^{(k)}_{l,j} * S_k(X(t_i))_{l,j} }

The weights are trained jointly with the rest of the network and remain
interpretable as an importance map over brain regions and spatial scales.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScatteringAttention(nn.Module):
    """Attention weights over the ``(node, channel)`` grid of coefficients.

    Parameters
    ----------
    n_nodes, n_channels:
        Shape of the coefficient grid produced by
        :class:`~neurospectrum.spatial.scattering.GraphScattering`.
    mode:
        ``"node"`` learns one weight per node (shared across scales),
        ``"channel"`` one weight per scattering channel (shared across nodes),
        ``"node_channel"`` the full ``alpha_{l,j}`` matrix.
    activation:
        Map from unconstrained parameters to non-negative weights: ``"abs"``,
        ``"softplus"`` or ``"sigmoid"``.

    Shapes
    ------
    input / output ``(..., n_nodes, n_channels)``
    """

    def __init__(
        self,
        n_nodes: int,
        n_channels: int,
        mode: str = "node_channel",
        activation: str = "softplus",
        init_std: float = 0.1,
    ) -> None:
        super().__init__()
        if mode not in {"node", "channel", "node_channel"}:
            raise ValueError(f"unknown attention mode: {mode!r}")
        if activation not in {"abs", "softplus", "sigmoid"}:
            raise ValueError(f"unknown attention activation: {activation!r}")

        self.n_nodes = int(n_nodes)
        self.n_channels = int(n_channels)
        self.mode = mode
        self.activation = activation

        if mode == "node":
            shape = (n_nodes, 1)
        elif mode == "channel":
            shape = (1, n_channels)
        else:
            shape = (n_nodes, n_channels)

        # Initialize so that the attention starts close to the uniform weights
        # of a plain scattering transform.
        offset = {"abs": 1.0, "softplus": float(np.log(np.e - 1.0)), "sigmoid": 0.0}[
            activation
        ]
        self.logits = nn.Parameter(offset + init_std * torch.randn(*shape))

    def weights(self) -> torch.Tensor:
        """Non-negative attention weights, broadcastable to the grid."""
        if self.activation == "abs":
            return self.logits.abs()
        if self.activation == "softplus":
            return F.softplus(self.logits)
        return torch.sigmoid(self.logits)

    def forward(self, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.shape[-2:] != (self.n_nodes, self.n_channels):
            raise ValueError(
                f"expected coefficients with trailing shape "
                f"({self.n_nodes}, {self.n_channels}), got "
                f"{tuple(coefficients.shape[-2:])}"
            )
        return coefficients * self.weights()

    def penalty(self) -> torch.Tensor:
        """L1 penalty encouraging a sparse, more interpretable importance map."""
        return self.weights().abs().mean()

    @torch.no_grad()
    def importance(self) -> Dict[str, np.ndarray]:
        """Attention broken down by node and by scattering channel."""
        weights = self.weights().detach().cpu().numpy()
        grid = np.broadcast_to(weights, (self.n_nodes, self.n_channels))
        return {
            "grid": np.array(grid),
            "node": grid.mean(axis=1),
            "channel": grid.mean(axis=0),
        }


class AttentiveScattering(nn.Module):
    """Convenience wrapper chaining scattering and attention.

    Takes the raw graph signal ``(..., T, N)`` and returns attention-weighted
    coefficients, either as a grid ``(..., T, N, C)`` or flattened to
    ``(..., T, N * C)``.
    """

    def __init__(self, scattering: nn.Module, attention: Optional[ScatteringAttention] = None):
        super().__init__()
        self.scattering = scattering
        self.attention = attention or ScatteringAttention(
            scattering.n_nodes, scattering.n_channels
        )

    @property
    def output_dim(self) -> int:
        return self.scattering.output_dim

    def forward(self, signal: torch.Tensor, flatten: bool = True) -> torch.Tensor:
        coefficients = self.attention(self.scattering(signal))
        if flatten:
            return coefficients.reshape(*coefficients.shape[:-2], -1)
        return coefficients


__all__ = ["ScatteringAttention", "AttentiveScattering"]
