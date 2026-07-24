"""Persistent homology of a latent trajectory -- paper Appendix A.

The latent trajectory is treated as a point cloud and filtered with a
Vietoris-Rips complex: as the filtration parameter grows, nearby timepoints
merge into connected components and larger-scale features such as loops appear.
Tracking the birth ``b_i`` and death ``d_i`` of every feature gives a
persistence diagram, and

    B(q, s) = #{ (b_i, d_i, q_i = q) | b_i <= s < d_i }

is the Betti curve of dimension ``q``.  For a trajectory that collapses to a
point (strong Kuramoto coupling) the ``H_0`` curve drops steeply; for an
extended trajectory (weak coupling) components stay separated over a long range
of scales.

``ripser`` is used when it is installed.  Without it ``H_0`` is still computed
exactly from the Euclidean minimum spanning tree; higher-dimensional homology
then needs ``ripser`` (or ``gudhi``) and an explicit warning is issued.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np


def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    sq = (points ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * points @ points.T
    np.maximum(d2, 0.0, out=d2)
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def _h0_from_mst(distances: np.ndarray) -> np.ndarray:
    """Exact ``H_0`` diagram of a Vietoris-Rips filtration.

    Components merge exactly at the edge weights of the Euclidean minimum
    spanning tree, so the finite part of the diagram is ``(0, w)`` for each MST
    edge, plus one essential class ``(0, inf)``.
    """
    n = distances.shape[0]
    if n == 0:
        return np.zeros((0, 2))
    if n == 1:
        return np.array([[0.0, np.inf]])

    # Prim's algorithm on the dense distance matrix.
    in_tree = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    best[0] = 0.0
    weights: List[float] = []
    for _ in range(n):
        masked = np.where(in_tree, np.inf, best)
        candidate = int(np.argmin(masked))
        if not np.isfinite(masked[candidate]):
            break
        in_tree[candidate] = True
        weights.append(float(masked[candidate]))
        best = np.minimum(best, distances[candidate])
    deaths = sorted(weights)[1:]  # the root was picked at weight zero

    diagram = np.zeros((len(deaths) + 1, 2))
    diagram[: len(deaths), 1] = deaths
    diagram[-1, 1] = np.inf
    return diagram


def persistence_diagrams(
    trajectory: np.ndarray,
    max_dim: int = 1,
    max_points: Optional[int] = 500,
) -> Dict[int, np.ndarray]:
    """Vietoris-Rips persistence diagrams of a ``(T, d)`` trajectory.

    Parameters
    ----------
    max_dim:
        Highest homology dimension (1 gives components and loops).
    max_points:
        Subsample the trajectory (uniformly in time) above this many points.
        Rips complexes grow combinatorially; the paper notes that practical
        implementations stay tractable for a few hundred points.

    Returns
    -------
    ``{dimension: (n_features, 2) array of (birth, death)}``.
    """
    points = np.asarray(trajectory, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError(f"expected a (T, d) trajectory, got shape {points.shape}")

    if max_points is not None and points.shape[0] > max_points:
        index = np.linspace(0, points.shape[0] - 1, max_points).astype(int)
        points = points[index]

    try:
        from ripser import ripser

        result = ripser(points, maxdim=max_dim)["dgms"]
        return {dim: np.asarray(result[dim], dtype=np.float64) for dim in range(max_dim + 1)}
    except ImportError:
        pass

    try:  # pragma: no cover - exercised only when gudhi is the available backend
        import gudhi

        rips = gudhi.RipsComplex(points=points)
        tree = rips.create_simplex_tree(max_dimension=max_dim + 1)
        tree.compute_persistence()
        return {
            dim: np.asarray(tree.persistence_intervals_in_dimension(dim), dtype=np.float64).reshape(-1, 2)
            for dim in range(max_dim + 1)
        }
    except ImportError:
        pass

    if max_dim > 0:
        warnings.warn(
            "Neither ripser nor gudhi is installed; only H_0 is available. "
            "Install ripser (`pip install ripser`) for loops and higher homology.",
            RuntimeWarning,
            stacklevel=2,
        )
    diagrams = {0: _h0_from_mst(_pairwise_distances(points))}
    for dim in range(1, max_dim + 1):
        diagrams[dim] = np.zeros((0, 2))
    return diagrams


def betti_curve(
    diagram: np.ndarray,
    filtration: np.ndarray,
) -> np.ndarray:
    """Betti number of a diagram at each value of ``filtration``."""
    diagram = np.asarray(diagram, dtype=np.float64).reshape(-1, 2)
    filtration = np.asarray(filtration, dtype=np.float64)
    if diagram.size == 0:
        return np.zeros_like(filtration)
    births = diagram[:, 0][None, :]
    deaths = diagram[:, 1][None, :]
    grid = filtration[:, None]
    return ((births <= grid) & (grid < deaths)).sum(axis=1).astype(np.float64)


def betti_curves(
    trajectory: np.ndarray,
    max_dim: int = 1,
    resolution: int = 64,
    max_filtration: Optional[float] = None,
    max_points: Optional[int] = 500,
) -> Dict[str, np.ndarray]:
    """Betti curves of every homology dimension up to ``max_dim``.

    Returns ``{"filtration": (resolution,), "H0": (resolution,), "H1": ...}``.
    The filtration grid spans ``[0, max_filtration]``; when not given, the
    largest finite death time is used, which makes the curves comparable across
    recordings only after the latent spaces are on the same scale.
    """
    diagrams = persistence_diagrams(trajectory, max_dim=max_dim, max_points=max_points)

    if max_filtration is None:
        finite = [
            diagram[np.isfinite(diagram[:, 1]), 1]
            for diagram in diagrams.values()
            if diagram.size
        ]
        finite = [values for values in finite if values.size]
        max_filtration = float(max(values.max() for values in finite)) if finite else 1.0
    max_filtration = max(float(max_filtration), 1e-8)

    grid = np.linspace(0.0, max_filtration, resolution)
    curves = {"filtration": grid}
    for dim, diagram in diagrams.items():
        curves[f"H{dim}"] = betti_curve(diagram, grid)
    return curves


def diagram_summary(diagram: np.ndarray) -> np.ndarray:
    """Six scalar statistics of a persistence diagram.

    ``[mean, std, max, sum of persistence, number of features, max death]`` --
    the same summary used in the NeuroMuse topological model, kept so that
    diagrams from recordings of different lengths yield fixed-size features.
    """
    diagram = np.asarray(diagram, dtype=np.float64).reshape(-1, 2)
    if diagram.size == 0:
        return np.zeros(6)
    finite = diagram[np.isfinite(diagram[:, 1])]
    if finite.size == 0:
        return np.zeros(6)
    persistence = finite[:, 1] - finite[:, 0]
    return np.array(
        [
            persistence.mean(),
            persistence.std() if persistence.size > 1 else 0.0,
            persistence.max(),
            persistence.sum(),
            float(persistence.size),
            finite[:, 1].max(),
        ]
    )


def topological_features(
    trajectory: np.ndarray,
    max_dim: int = 1,
    resolution: int = 64,
    max_filtration: Optional[float] = None,
    max_points: Optional[int] = 500,
    include_summary: bool = True,
) -> np.ndarray:
    """Flat topological feature vector: Betti curves plus diagram statistics."""
    diagrams = persistence_diagrams(trajectory, max_dim=max_dim, max_points=max_points)

    if max_filtration is None:
        finite = [
            diagram[np.isfinite(diagram[:, 1]), 1]
            for diagram in diagrams.values()
            if diagram.size
        ]
        finite = [values for values in finite if values.size]
        max_filtration = float(max(values.max() for values in finite)) if finite else 1.0
    grid = np.linspace(0.0, max(float(max_filtration), 1e-8), resolution)

    parts = [betti_curve(diagrams[dim], grid) for dim in range(max_dim + 1)]
    if include_summary:
        parts += [diagram_summary(diagrams[dim]) for dim in range(max_dim + 1)]
    return np.concatenate(parts)


def topological_feature_dim(
    max_dim: int = 1, resolution: int = 64, include_summary: bool = True
) -> int:
    per_dim = resolution + (6 if include_summary else 0)
    return (max_dim + 1) * per_dim


__all__ = [
    "persistence_diagrams",
    "betti_curve",
    "betti_curves",
    "diagram_summary",
    "topological_features",
    "topological_feature_dim",
]
