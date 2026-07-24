"""Path signatures of a latent trajectory -- paper Appendix A, Fig. A.8.

The order-``k`` signature of a path ``z: [a, b] -> R^d`` is the tensor of
iterated integrals

    S^{i_1...i_k}(z) = int_a^b ... int_a^{t_2} dz_{i_1}(t_1) ... dz_{i_k}(t_k)

Level 1 is the net displacement along each axis, level 2 the signed areas swept
between coordinate pairs (curvature and directional co-dependence), level 3 the
volumetric / torsion-like terms.  Signatures are invariant to reparameterization
and preserve the temporal ordering of events.

For a piecewise-linear path the signature of each segment is ``exp(dz)`` and
segments are combined with Chen's identity, which is what
:func:`path_signature` implements.  Everything is written in PyTorch and is
differentiable, so signatures can be optimized end to end.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn


def signature_dim(channels: int, depth: int) -> int:
    """Length of the flattened signature (levels ``1..depth``)."""
    return sum(channels ** level for level in range(1, depth + 1))


def _segment_signature(increments: torch.Tensor, depth: int) -> List[torch.Tensor]:
    """Signature of each straight segment: ``dz^{(k)} / k!``.

    ``increments`` is ``(..., d)``; level ``k`` is returned as ``(..., d^k)``.
    """
    levels = [increments]
    outer = increments
    factorial = 1.0
    for level in range(2, depth + 1):
        factorial *= level
        outer = (outer.unsqueeze(-1) * increments.unsqueeze(-2)).reshape(
            *increments.shape[:-1], -1
        )
        levels.append(outer / factorial)
    return levels


def _chen_combine(
    left: List[torch.Tensor], right: List[torch.Tensor], channels: int, depth: int
) -> List[torch.Tensor]:
    """Chen's identity: signature of the concatenation of two paths."""
    combined = []
    for level in range(1, depth + 1):
        term = left[level - 1] + right[level - 1]
        for split in range(1, level):
            a = left[split - 1].reshape(*left[split - 1].shape[:-1], channels ** split, 1)
            b = right[level - split - 1].reshape(
                *right[level - split - 1].shape[:-1], 1, channels ** (level - split)
            )
            term = term + (a * b).reshape(*term.shape)
        combined.append(term)
    return combined


def path_signature(
    trajectory: torch.Tensor, depth: int = 3, normalize: bool = True
) -> torch.Tensor:
    """Signature of a ``(B, T, d)`` (or ``(T, d)``) path up to ``depth``.

    Parameters
    ----------
    normalize:
        Scale level ``k`` by ``k!`` so that the magnitudes of successive levels
        stay comparable -- otherwise higher levels vanish and contribute nothing
        to a downstream linear layer.

    Returns
    -------
    ``(B, signature_dim(d, depth))`` tensor, levels concatenated in order.
    """
    squeeze = trajectory.dim() == 2
    if squeeze:
        trajectory = trajectory.unsqueeze(0)
    if trajectory.dim() != 3:
        raise ValueError(
            f"expected (B, T, d) trajectories, got shape {tuple(trajectory.shape)}"
        )
    if depth < 1:
        raise ValueError("depth must be >= 1")

    channels = trajectory.shape[-1]
    increments = trajectory[:, 1:] - trajectory[:, :-1]  # (B, T-1, d)
    if increments.shape[1] == 0:
        zeros = trajectory.new_zeros(trajectory.shape[0], signature_dim(channels, depth))
        return zeros.squeeze(0) if squeeze else zeros

    segments = _segment_signature(increments, depth)  # each (B, T-1, d^k)

    # Sequentially fold segments together with Chen's identity.
    signature = [segments[level][:, 0] for level in range(depth)]
    for step in range(1, increments.shape[1]):
        segment = [segments[level][:, step] for level in range(depth)]
        signature = _chen_combine(signature, segment, channels, depth)

    if normalize:
        factorial = 1.0
        rescaled = []
        for level in range(1, depth + 1):
            factorial *= level
            rescaled.append(signature[level - 1] * factorial)
        signature = rescaled

    flat = torch.cat(signature, dim=-1)
    return flat.squeeze(0) if squeeze else flat


def path_signature_numpy(
    trajectory: np.ndarray, depth: int = 3, normalize: bool = True
) -> np.ndarray:
    """numpy convenience wrapper around :func:`path_signature`."""
    tensor = torch.as_tensor(np.asarray(trajectory, dtype=np.float32))
    with torch.no_grad():
        return path_signature(tensor, depth=depth, normalize=normalize).numpy()


class PathSignature(nn.Module):
    """Path signature as a module, optionally after a learned projection.

    The signature dimension grows as ``d + d^2 + ... + d^depth``; projecting the
    latent trajectory to a handful of dimensions first (``project_dim``) keeps
    the feature vector small, mirroring the paper's use of a 3D trajectory.
    """

    def __init__(
        self,
        channels: int,
        depth: int = 3,
        project_dim: Optional[int] = None,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.depth = int(depth)
        self.normalize = bool(normalize)
        self.projection = (
            nn.Linear(channels, project_dim, bias=False) if project_dim else None
        )
        self.channels = int(project_dim or channels)

    @property
    def output_dim(self) -> int:
        return signature_dim(self.channels, self.depth)

    def forward(self, trajectory: torch.Tensor) -> torch.Tensor:
        if self.projection is not None:
            trajectory = self.projection(trajectory)
        return path_signature(trajectory, depth=self.depth, normalize=self.normalize)


__all__ = [
    "path_signature",
    "path_signature_numpy",
    "signature_dim",
    "PathSignature",
]
