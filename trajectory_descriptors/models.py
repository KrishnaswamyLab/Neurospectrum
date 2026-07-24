"""Downstream predictors over trajectory descriptors.

Two ways of consuming the descriptors are provided:

:class:`DescriptorPredictor`
    The post-hoc route: descriptors are computed once from frozen latent
    trajectories and fed to a feed-forward network (the paper's default
    modular pipeline).

:class:`EndToEndPredictor`
    The joint route: the differentiable descriptors (curvature, path
    signatures, RNN) are computed *inside* the network from the encoder output,
    so the encoder, latent representation and predictor are optimized together.
    Betti curves are not differentiable here and enter as a precomputed side
    input when requested.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from trajectory_descriptors.curvature import DifferentiableCurvature
from trajectory_descriptors.path_signature import PathSignature
from trajectory_descriptors.rnn import RNNSummary


def _mlp(dims: Sequence[int], dropout: float, batch_norm: bool = True) -> nn.Sequential:
    layers: list = []
    for index in range(len(dims) - 1):
        layers.append(nn.Linear(dims[index], dims[index + 1]))
        if index < len(dims) - 2:
            if batch_norm:
                layers.append(nn.BatchNorm1d(dims[index + 1]))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class DescriptorPredictor(nn.Module):
    """Feed-forward head over a concatenated descriptor vector.

    ``task="regression"`` returns raw values (e.g. the Kuramoto coupling
    strength), ``task="classification"`` returns logits.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.3,
        task: str = "regression",
    ) -> None:
        super().__init__()
        if task not in {"regression", "classification"}:
            raise ValueError(f"unknown task: {task!r}")
        self.task = task
        self.network = _mlp([input_dim, *hidden_dims, output_dim], dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)

    def loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.task == "regression":
            return nn.functional.mse_loss(prediction.squeeze(-1), target.squeeze(-1).float())
        return nn.functional.cross_entropy(prediction, target.long().squeeze(-1))


class EndToEndPredictor(nn.Module):
    """Differentiable descriptors computed inside the network.

    Parameters
    ----------
    encoder:
        Module mapping a batch of inputs to latent trajectories ``(B, T, d)``.
        Typically :class:`~neurospectrum.temporal.autoencoder.NeurospectrumEncoder`
        or a wrapper around a trained
        :class:`~neurospectrum.temporal.autoencoder.TrajectoryAutoencoder`.
    latent_dim:
        Dimension ``d`` of the latent trajectory.
    n_timepoints:
        Sequence length, needed to size the curvature branch.
    extra_feature_dim:
        Width of precomputed features (e.g. Betti curves) concatenated to the
        differentiable ones.
    """

    def __init__(
        self,
        encoder: nn.Module,
        latent_dim: int,
        n_timepoints: int,
        output_dim: int = 1,
        use_curvature: bool = True,
        use_path_signature: bool = True,
        use_rnn: bool = True,
        signature_depth: int = 3,
        signature_dim: Optional[int] = 3,
        rnn_hidden_dim: int = 64,
        curvature_drop_edges: int = 5,
        extra_feature_dim: int = 0,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.3,
        task: str = "regression",
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        if freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)

        feature_dim = int(extra_feature_dim)

        self.curvature = None
        if use_curvature:
            self.curvature = DifferentiableCurvature(drop_edges=curvature_drop_edges)
            curvature_dim = n_timepoints - 2 * curvature_drop_edges
            if curvature_dim <= 0:
                raise ValueError(
                    "curvature_drop_edges is too large for the sequence length"
                )
            feature_dim += curvature_dim

        self.signature = None
        if use_path_signature:
            self.signature = PathSignature(
                latent_dim, depth=signature_depth, project_dim=signature_dim
            )
            feature_dim += self.signature.output_dim

        self.rnn = None
        if use_rnn:
            self.rnn = RNNSummary(latent_dim, hidden_dim=rnn_hidden_dim)
            feature_dim += self.rnn.output_dim

        if feature_dim == 0:
            raise ValueError("at least one descriptor must be enabled")

        self.head = DescriptorPredictor(
            input_dim=feature_dim,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            task=task,
        )
        self.feature_dim = feature_dim
        self.task = task

    def descriptors(
        self, latent: torch.Tensor, extra: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        parts = []
        if self.curvature is not None:
            parts.append(self.curvature(latent))
        if self.signature is not None:
            parts.append(self.signature(latent))
        if self.rnn is not None:
            parts.append(self.rnn(latent))
        if extra is not None:
            parts.append(extra)
        return torch.cat(parts, dim=-1)

    def forward(
        self, inputs: torch.Tensor, extra: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        encoded = self.encoder(inputs)
        latent = encoded["latent"] if isinstance(encoded, dict) else encoded
        features = self.descriptors(latent, extra=extra)
        return {
            "prediction": self.head(features),
            "latent": latent,
            "features": features,
        }

    def loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.head.loss(prediction, target)


class LatentEncoderWrapper(nn.Module):
    """Adapt a trained :class:`TrajectoryAutoencoder` to the end-to-end model.

    Encodes ``(B, T, N, C)`` coefficients (or ``(B, T, F)`` flattened features)
    into latent trajectories ``(B, T, d)``.
    """

    def __init__(self, autoencoder: nn.Module) -> None:
        super().__init__()
        self.autoencoder = autoencoder

    def forward(self, coefficients: torch.Tensor) -> torch.Tensor:
        return self.autoencoder.encode(coefficients)


__all__ = ["DescriptorPredictor", "EndToEndPredictor", "LatentEncoderWrapper"]
