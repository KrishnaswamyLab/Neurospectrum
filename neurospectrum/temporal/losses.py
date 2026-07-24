"""Losses for the temporal module -- paper Sec. 3.2.

``L = L_recon + lambda * L_T-PHATE`` with

    L_recon   = (1/N) sum_i || S(X(t_i)) - S^(X(t_i)) ||_2^2
    L_T-PHATE = sum_{i,j} ( || z(t_i) - z(t_j) ||_2 - D_diff(i, j) )^2
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def reconstruction_loss(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared reconstruction error over timepoints and features."""
    return F.mse_loss(reconstruction, target)


def latent_distances(latent: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Euclidean distances between latent states, safe to differentiate.

    The square root of the expanded squared distance is used rather than
    ``torch.cdist``: the gradient of ``cdist`` is not finite at zero distance
    (which the diagonal always hits), and its backward pass is unimplemented on
    the MPS backend.  Clamping the squared form before the square root fixes
    both.
    """
    squared_norm = (latent ** 2).sum(dim=-1, keepdim=True)
    squared = squared_norm + squared_norm.transpose(-1, -2) - 2.0 * (
        latent @ latent.transpose(-1, -2)
    )
    return torch.sqrt(squared.clamp_min(eps))


def tphate_loss(
    latent: torch.Tensor,
    target_distances: torch.Tensor,
    exclude_diagonal: bool = True,
) -> torch.Tensor:
    """Align latent Euclidean distances with T-PHATE diffusion distances.

    Parameters
    ----------
    latent:
        ``(T, d)`` or ``(B, T, d)`` latent states.
    target_distances:
        ``(T, T)`` or ``(B, T, T)`` pre-computed T-PHATE distances.
    """
    if latent.dim() == 2:
        latent = latent.unsqueeze(0)
        target_distances = target_distances.unsqueeze(0)

    distances = latent_distances(latent)
    residual = (distances - target_distances) ** 2

    if exclude_diagonal:
        n = residual.shape[-1]
        mask = ~torch.eye(n, dtype=torch.bool, device=residual.device)
        return residual[..., mask].mean()
    return residual.mean()


def neurospectrum_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    latent: torch.Tensor,
    target_distances: Optional[torch.Tensor] = None,
    lambda_tphate: float = 1.0,
    attention_penalty: Optional[torch.Tensor] = None,
    lambda_attention: float = 0.0,
) -> dict:
    """Total stage-1 objective, with the individual terms reported separately."""
    recon = reconstruction_loss(reconstruction, target)
    total = recon
    terms = {"recon": recon}

    if target_distances is not None and lambda_tphate > 0:
        geometry = tphate_loss(latent, target_distances)
        total = total + lambda_tphate * geometry
        terms["tphate"] = geometry

    if attention_penalty is not None and lambda_attention > 0:
        total = total + lambda_attention * attention_penalty
        terms["attention"] = attention_penalty

    terms["total"] = total
    return terms


__all__ = [
    "reconstruction_loss",
    "tphate_loss",
    "latent_distances",
    "neurospectrum_loss",
]
