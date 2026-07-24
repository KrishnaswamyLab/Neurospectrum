"""T-PHATE regularized autoencoder -- paper Sec. 3.2.

The encoder ``E`` maps the (attention-weighted) scattering coefficients of a
timepoint to a latent state ``z(t_i) = E(S(X(t_i))) in R^d``; the decoder ``D``
reconstructs them.  Training combines a reconstruction loss with a T-PHATE
regularizer that aligns Euclidean distances in latent space with diffusion
distances between timepoints, so the latent trajectory is smooth in time and
faithful to the intrinsic geometry of the data.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from neurospectrum.spatial.attention import ScatteringAttention


def _mlp(dims: Sequence[int], dropout: float, final_activation: bool = False) -> nn.Sequential:
    layers: list = []
    for index in range(len(dims) - 1):
        layers.append(nn.Linear(dims[index], dims[index + 1]))
        is_last = index == len(dims) - 2
        if not is_last or final_activation:
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class TrajectoryAutoencoder(nn.Module):
    """MLP autoencoder over per-timepoint scattering coefficients.

    Parameters
    ----------
    input_dim:
        ``n_nodes * n_channels`` -- the flattened coefficient dimension.
    latent_dim:
        Dimension ``d`` of the latent trajectory.
    hidden_dims:
        Encoder widths; the decoder mirrors them.
    attention:
        Optional :class:`~neurospectrum.spatial.attention.ScatteringAttention`
        applied to the ``(n_nodes, n_channels)`` grid before encoding.  When
        given, ``forward`` accepts either the grid or the flattened features.

    Shapes
    ------
    input  ``(..., input_dim)`` or ``(..., n_nodes, n_channels)``
    latent ``(..., latent_dim)``
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.1,
        attention: Optional[ScatteringAttention] = None,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.attention = attention

        dims = [self.input_dim, *hidden_dims, self.latent_dim]
        self.encoder = _mlp(dims, dropout)
        self.decoder = _mlp(list(reversed(dims)), dropout)

    def _apply_attention(self, x: torch.Tensor) -> torch.Tensor:
        if self.attention is None:
            return x.reshape(*x.shape[:-2], -1) if x.shape[-1] != self.input_dim else x
        grid_shape = (self.attention.n_nodes, self.attention.n_channels)
        if x.shape[-2:] != grid_shape:
            x = x.reshape(*x.shape[:-1], *grid_shape)
        return self.attention(x).reshape(*x.shape[:-2], -1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self._apply_attention(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self._apply_attention(x)
        latent = self.encoder(features)
        reconstruction = self.decoder(latent)
        return {
            "latent": latent,
            "reconstruction": reconstruction,
            "target": features,
        }

    @torch.no_grad()
    def latent_trajectory(
        self, x: torch.Tensor, batch_size: int = 512
    ) -> torch.Tensor:
        """Encode a whole recording without tracking gradients."""
        was_training = self.training
        self.eval()
        chunks = [
            self.encode(x[start : start + batch_size])
            for start in range(0, x.shape[0], batch_size)
        ]
        if was_training:
            self.train()
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def attention_importance(self) -> Optional[Dict[str, np.ndarray]]:
        return None if self.attention is None else self.attention.importance()


class NeurospectrumEncoder(nn.Module):
    """Spatial + temporal modules chained end to end.

    Maps a raw graph signal ``(..., T, N)`` straight to a latent trajectory
    ``(..., T, d)``, keeping scattering, attention and the autoencoder
    differentiable so downstream descriptors can be optimized jointly.
    """

    def __init__(self, scattering: nn.Module, autoencoder: TrajectoryAutoencoder) -> None:
        super().__init__()
        self.scattering = scattering
        self.autoencoder = autoencoder

    def forward(self, signal: torch.Tensor) -> Dict[str, torch.Tensor]:
        coefficients = self.scattering(signal)  # (..., T, N, C)
        out = self.autoencoder(coefficients)
        out["coefficients"] = coefficients
        return out

    def encode(self, signal: torch.Tensor) -> torch.Tensor:
        return self.autoencoder.encode(self.scattering(signal))


__all__ = ["TrajectoryAutoencoder", "NeurospectrumEncoder"]
