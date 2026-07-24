"""Curvature of a latent trajectory -- paper Appendix A, Fig. A.7.

Two estimators are provided:

:func:`circle_fit_curvature`
    The estimator described in the paper.  At every point ``p`` a symmetric
    neighbourhood (5% of the trajectory by default) is centred, an SVD gives the
    local plane, a circle is fitted to the projected points by least squares and
    the curvature is ``1 / r``.  numpy only, and not differentiable.

:class:`DifferentiableCurvature`
    A finite-difference Frenet estimator, ``kappa = |a_perp| / |v|^2``, written
    in PyTorch so curvature can sit inside the end-to-end model.

Both return one curvature value per timepoint (minus dropped edges).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _fit_circle_2d(points: np.ndarray) -> float:
    """Least-squares circle radius through 2D ``points``; ``inf`` if collinear."""
    x, y = points[:, 0], points[:, 1]
    design = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    rhs = x ** 2 + y ** 2
    try:
        solution, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return np.inf
    center_x, center_y, offset = solution
    squared = offset + center_x ** 2 + center_y ** 2
    if not np.isfinite(squared) or squared <= 0:
        return np.inf
    return float(np.sqrt(squared))


def circle_fit_curvature(
    trajectory: np.ndarray,
    window_frac: float = 0.05,
    min_window: int = 5,
    drop_edges: bool = True,
    planarity_tol: float = 1e-8,
) -> np.ndarray:
    """Curvature profile of a ``(T, d)`` trajectory by local circle fitting.

    Parameters
    ----------
    window_frac:
        Neighbourhood size as a fraction of the trajectory length (the paper's
        hyper-parameter, 5%).
    drop_edges:
        Skip points whose symmetric neighbourhood would run off either end;
        those entries are returned as ``nan`` when ``False``.
    planarity_tol:
        A neighbourhood whose second singular value is below this fraction of
        the first is collinear -- the local plane, and therefore the fitted
        circle, is numerical noise -- so the curvature is reported as zero.

    Returns
    -------
    (T,) array of curvature values (``nan`` where undefined).
    """
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.ndim != 2:
        raise ValueError(f"expected a (T, d) trajectory, got shape {trajectory.shape}")
    n_points = trajectory.shape[0]

    half = max(int(round(window_frac * n_points)) // 2, max(min_window, 3) // 2)
    curvature = np.full(n_points, np.nan)

    for index in range(n_points):
        start, end = index - half, index + half + 1
        if start < 0 or end > n_points:
            if drop_edges:
                continue
            start, end = max(start, 0), min(end, n_points)
        neighbourhood = trajectory[start:end]
        if neighbourhood.shape[0] < 3:
            continue

        centered = neighbourhood - neighbourhood.mean(axis=0, keepdims=True)
        # Right singular vectors span the local plane of the curve.
        try:
            _, singular, components = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        if components.shape[0] < 2 or singular[0] <= 0:
            continue
        if singular[1] <= planarity_tol * singular[0]:
            # Collinear neighbourhood: the curve is locally straight.
            curvature[index] = 0.0
            continue
        projected = centered @ components[:2].T

        radius = _fit_circle_2d(projected)
        curvature[index] = 0.0 if not np.isfinite(radius) or radius == 0 else 1.0 / radius

    return curvature


def curvature_summary(curvature: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Fixed-length summary of a curvature profile.

    Quantiles of the profile plus mean, std, max and total absolute variation --
    invariant to the trajectory length, so recordings of different durations
    yield comparable feature vectors.
    """
    values = np.asarray(curvature, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.zeros(n_bins + 4)

    quantiles = np.quantile(values, np.linspace(0.0, 1.0, n_bins))
    variation = float(np.abs(np.diff(values)).sum()) if values.size > 1 else 0.0
    return np.concatenate(
        [
            quantiles,
            [values.mean(), values.std(), values.max(), variation],
        ]
    )


class DifferentiableCurvature(nn.Module):
    """Finite-difference curvature, ``kappa = |a_perp| / |v|^2``.

    Central differences give the velocity and acceleration of the trajectory;
    the component of the acceleration orthogonal to the velocity divided by the
    squared speed is the curvature of the curve.  Fully differentiable, so the
    encoder can be optimized through it.

    Shapes
    ------
    input  ``(B, T, d)``
    output ``(B, T - 2 * drop_edges)``
    """

    def __init__(self, drop_edges: int = 5, eps: float = 1e-8) -> None:
        super().__init__()
        self.drop_edges = int(drop_edges)
        self.eps = float(eps)

    def forward(self, trajectory: torch.Tensor) -> torch.Tensor:
        if trajectory.dim() != 3:
            raise ValueError(
                f"expected (B, T, d) trajectories, got shape {tuple(trajectory.shape)}"
            )
        n_dims = trajectory.shape[-1]
        transposed = trajectory.transpose(1, 2)  # (B, d, T)
        padded = F.pad(transposed, (1, 1), mode="replicate")

        first = torch.tensor(
            [-0.5, 0.0, 0.5], dtype=trajectory.dtype, device=trajectory.device
        ).view(1, 1, 3).repeat(n_dims, 1, 1)
        second = torch.tensor(
            [1.0, -2.0, 1.0], dtype=trajectory.dtype, device=trajectory.device
        ).view(1, 1, 3).repeat(n_dims, 1, 1)

        velocity = F.conv1d(padded, first, groups=n_dims).transpose(1, 2)
        acceleration = F.conv1d(padded, second, groups=n_dims).transpose(1, 2)

        speed = velocity.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        direction = velocity / speed
        parallel = (acceleration * direction).sum(dim=-1, keepdim=True) * direction
        orthogonal = acceleration - parallel
        curvature = orthogonal.norm(dim=-1) / speed.squeeze(-1) ** 2

        if self.drop_edges > 0:
            curvature = curvature[:, self.drop_edges : -self.drop_edges]
        return curvature


__all__ = [
    "circle_fit_curvature",
    "curvature_summary",
    "DifferentiableCurvature",
]
