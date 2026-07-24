"""Graph construction utilities.

Neurospectrum models the measured neural substrate as a graph ``G = (V, E)``
whose vertices are neural units (voxels, parcels, cells, oscillators) and whose
edges encode spatial proximity, anatomical connectivity or functional coupling.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def hexagonal_lattice(n_rows: int, n_cols: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build a hexagonal lattice with ``n_rows * n_cols`` nodes.

    Odd rows are offset by half a cell so that every interior node has six
    neighbours, matching the oscillator arrangement used in the paper.

    Returns
    -------
    adjacency : (N, N) float array
        Binary adjacency matrix.
    coordinates : (N, 2) float array
        Planar coordinates of each node, useful for plotting.
    """
    coords = []
    for r in range(n_rows):
        for c in range(n_cols):
            x = c + 0.5 * (r % 2)
            y = r * np.sqrt(3.0) / 2.0
            coords.append((x, y))
    coordinates = np.asarray(coords, dtype=float)

    # Nearest-neighbour distance on this lattice is exactly 1.
    adjacency = radius_graph(coordinates, radius=1.05, binary=True)
    return adjacency, coordinates


def radius_graph(
    coordinates: np.ndarray, radius: float, binary: bool = True
) -> np.ndarray:
    """Connect every pair of nodes closer than ``radius``."""
    d = _pairwise_distances(coordinates)
    adjacency = (d <= radius).astype(float)
    np.fill_diagonal(adjacency, 0.0)
    if not binary:
        adjacency = adjacency * np.exp(-(d ** 2) / (2.0 * radius ** 2))
        np.fill_diagonal(adjacency, 0.0)
    return adjacency


def knn_graph(coordinates: np.ndarray, k: int = 6, symmetric: bool = True) -> np.ndarray:
    """Binary k-nearest-neighbour graph from node coordinates."""
    d = _pairwise_distances(coordinates)
    np.fill_diagonal(d, np.inf)
    n = d.shape[0]
    k = min(k, n - 1)
    adjacency = np.zeros_like(d)
    neighbours = np.argsort(d, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    adjacency[rows, neighbours.ravel()] = 1.0
    if symmetric:
        adjacency = np.maximum(adjacency, adjacency.T)
    return adjacency


def gaussian_kernel_graph(
    coordinates: np.ndarray, sigma: float = 20.0, threshold: float = 0.0
) -> np.ndarray:
    """Gaussian affinity graph, thresholded to keep the graph sparse.

    This is the construction used for fNIRS channel positions and for parcel
    centroids of an anatomical atlas (e.g. DiFuMo).
    """
    d = _pairwise_distances(coordinates)
    adjacency = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    adjacency[adjacency <= threshold] = 0.0
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def lazy_random_walk(adjacency: np.ndarray) -> np.ndarray:
    """Lazy random walk operator ``R = 0.5 (I + A D^-1)``.

    Isolated nodes (zero degree) keep their own value, i.e. the corresponding
    column of ``A D^-1`` is set to zero.
    """
    adjacency = np.asarray(adjacency, dtype=float)
    degree = adjacency.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        transition = adjacency / degree[None, :]
    transition[~np.isfinite(transition)] = 0.0
    return 0.5 * (np.eye(adjacency.shape[0]) + transition)


def _pairwise_distances(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sq = (x ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * x @ x.T
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


def graph_from_coordinates(
    coordinates: np.ndarray,
    method: str = "knn",
    k: int = 6,
    radius: Optional[float] = None,
    sigma: float = 20.0,
    threshold: float = 0.0,
) -> np.ndarray:
    """Dispatch helper used by the data loaders."""
    if method == "knn":
        return knn_graph(coordinates, k=k)
    if method == "radius":
        if radius is None:
            raise ValueError("`radius` must be given for method='radius'")
        return radius_graph(coordinates, radius=radius)
    if method == "gaussian":
        return gaussian_kernel_graph(coordinates, sigma=sigma, threshold=threshold)
    raise ValueError(f"unknown graph construction method: {method!r}")


__all__ = [
    "hexagonal_lattice",
    "radius_graph",
    "knn_graph",
    "gaussian_kernel_graph",
    "graph_from_coordinates",
    "lazy_random_walk",
]
