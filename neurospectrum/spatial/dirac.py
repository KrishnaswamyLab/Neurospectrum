"""Discrete Dirac signal processing for Neurospectrum.

This module implements a 2-dimensional simplicial complex (vertices, edges,
triangles), its discrete Dirac operator, unsupervised signal-adaptive spectral
filters, and a dataset wrapper that appends Dirac features to graph-wavelet
scattering features.

Expected signal layout
----------------------
signals: float array with shape (n_scans, n_timepoints, n_rois).

The implementation uses sparse matrices throughout. The Dirac operator is
symmetric and satisfies D @ D = block_diag(L0, L1, L2), where Lk are the
combinatorial Hodge Laplacians.

Betti numbers are computed over GF(2) (the two-element field), which is stated
explicitly because Betti numbers can in principle depend on the coefficient
field when torsion is present.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


@dataclass
class SimplicialComplex:
    """Finite simplicial complex containing vertices, edges and 2-simplices."""
    n_nodes: int
    edges: np.ndarray                 # (E, 2), ordered (tail, head)
    triangles: np.ndarray             # (F, 3), consistently oriented
    B1: sp.csr_matrix                 # (N, E), vertex-edge incidence
    B2: sp.csr_matrix                 # (E, F), edge-triangle incidence
    adjacency: sp.csr_matrix
    order_key: np.ndarray

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])

    @property
    def n_triangles(self) -> int:
        return int(self.triangles.shape[0])

    @property
    def dim(self) -> int:
        return int(self.n_nodes + self.n_edges + self.n_triangles)

    def summary(self) -> str:
        return (f"{self.n_nodes} nodes, {self.n_edges} edges, "
                f"{self.n_triangles} triangles; total Dirac dimension {self.dim}")


def _as_symmetric_adjacency(adjacency: Any) -> sp.csr_matrix:
    A = sp.csr_matrix(adjacency, dtype=np.float64)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"adjacency must be square, got {A.shape}")
    A = A.maximum(A.T)
    A.setdiag(0)
    A.eliminate_zeros()
    # Preserve edge weights until optional kNN pruning has selected the strongest
    # neighbors. Topological incidence matrices below use only the nonzero pattern.
    A.data = np.abs(A.data)
    A.eliminate_zeros()
    return A.tocsr()


def count_triangles(adjacency: Any) -> int:
    """Count undirected 3-cliques in the nonzero pattern of adjacency."""
    A = _as_symmetric_adjacency(adjacency)
    A.data[:] = 1.0
    # For a simple undirected graph, trace(A^3)/6 is the triangle count.
    A2 = A @ A
    return int(round(float((A2.multiply(A)).sum()) / 6.0))


def _prune_knn(A: sp.csr_matrix, knn: Optional[int]) -> sp.csr_matrix:
    if knn is None:
        return A
    n = A.shape[0]
    k = int(knn)
    if k < 1:
        raise ValueError("knn must be >= 1 or None")
    dense = A.toarray()
    keep = np.zeros((n, n), dtype=bool)
    for i in range(n):
        row = dense[i].copy()
        row[i] = 0
        nz = np.flatnonzero(row > 0)
        if nz.size:
            chosen = nz[np.argsort(row[nz])[-min(k, nz.size):]]
            keep[i, chosen] = True
    # Union symmetrization: an edge survives if either endpoint selected it.
    keep |= keep.T
    np.fill_diagonal(keep, False)
    return sp.csr_matrix(keep.astype(np.float64))


def complex_from_adjacency(
    adjacency: Any,
    knn: Optional[int] = 8,
    max_triangles: Optional[int] = 50_000,
    order_key: Optional[Sequence[float]] = None,
) -> SimplicialComplex:
    """Build the clique complex through dimension two from an ROI adjacency.

    Edges and triangles are oriented by ascending ``order_key``. If no key is
    supplied, ROI index determines orientation. The kNN pruning is applied
    before triangle enumeration to control the number of 2-simplices.
    """
    A = _prune_knn(_as_symmetric_adjacency(adjacency), knn)
    # The simplicial complex depends on edge existence, not edge weight.
    A.data[:] = 1.0
    n = A.shape[0]
    key = np.arange(n, dtype=float) if order_key is None else np.asarray(order_key, dtype=float)
    if key.shape != (n,):
        raise ValueError(f"order_key must have shape ({n},), got {key.shape}")
    if not np.isfinite(key).all():
        raise ValueError("order_key must contain only finite values")

    coo = sp.triu(A, k=1, format="coo")
    pairs = list(zip(coo.row.tolist(), coo.col.tolist()))
    edges_list: List[Tuple[int, int]] = []
    for i, j in pairs:
        if (key[i], i) <= (key[j], j):
            edges_list.append((int(i), int(j)))
        else:
            edges_list.append((int(j), int(i)))
    edges_list.sort(key=lambda e: (e[0], e[1]))
    edges = np.asarray(edges_list, dtype=np.int64).reshape(-1, 2)
    edge_index = {tuple(e): idx for idx, e in enumerate(edges_list)}

    # Enumerate each 3-clique once using neighbor-set intersections.
    nbrs = [set(A.indices[A.indptr[i]:A.indptr[i + 1]].tolist()) for i in range(n)]
    triangles_list: List[Tuple[int, int, int]] = []
    for i in range(n):
        for j in sorted(v for v in nbrs[i] if v > i):
            common = nbrs[i].intersection(nbrs[j])
            for k in sorted(v for v in common if v > j):
                tri = tuple(sorted((i, j, k), key=lambda v: (key[v], v)))
                triangles_list.append(tri)
                if max_triangles is not None and len(triangles_list) > int(max_triangles):
                    raise ValueError(
                        f"complex exceeds max_triangles={max_triangles}; "
                        "increase DIRAC_MAX_TRIANGLES or reduce DIRAC_KNN"
                    )
    triangles = np.asarray(triangles_list, dtype=np.int64).reshape(-1, 3)

    # B1[:, e] = boundary(head) - boundary(tail).
    b1_rows: List[int] = []
    b1_cols: List[int] = []
    b1_data: List[float] = []
    for eidx, (tail, head) in enumerate(edges):
        b1_rows.extend([int(tail), int(head)])
        b1_cols.extend([eidx, eidx])
        b1_data.extend([-1.0, 1.0])
    B1 = sp.coo_matrix((b1_data, (b1_rows, b1_cols)), shape=(n, len(edges))).tocsr()

    # Boundary of oriented [a,b,c] is [b,c] - [a,c] + [a,b].
    b2_rows: List[int] = []
    b2_cols: List[int] = []
    b2_data: List[float] = []
    for tidx, (a, b, c) in enumerate(triangles):
        for u, v, coefficient in ((b, c, 1.0), (a, c, -1.0), (a, b, 1.0)):
            if (key[u], u) <= (key[v], v):
                ekey, sign = (int(u), int(v)), 1.0
            else:
                ekey, sign = (int(v), int(u)), -1.0
            eidx = edge_index[ekey]
            b2_rows.append(eidx)
            b2_cols.append(tidx)
            b2_data.append(coefficient * sign)
    B2 = sp.coo_matrix(
        (b2_data, (b2_rows, b2_cols)), shape=(len(edges), len(triangles))
    ).tocsr()

    # Fundamental chain-complex identity: B1 @ B2 == 0.
    if B1.shape[1] and B2.shape[1]:
        boundary_error = (B1 @ B2).nnz
        if boundary_error:
            raise RuntimeError(f"invalid orientation: B1 @ B2 has {boundary_error} nonzeros")

    return SimplicialComplex(n, edges, triangles, B1, B2, A, key)


def hodge_laplacians(cx: SimplicialComplex):
    """Return the 0-, 1-, and 2-Hodge Laplacians."""
    L0 = (cx.B1 @ cx.B1.T).tocsr()
    L1 = (cx.B1.T @ cx.B1 + cx.B2 @ cx.B2.T).tocsr()
    L2 = (cx.B2.T @ cx.B2).tocsr()
    return L0, L1, L2


def dirac_operator(cx: SimplicialComplex) -> sp.csr_matrix:
    """Return the symmetric discrete Dirac operator D = d + d* ."""
    z_nn = sp.csr_matrix((cx.n_nodes, cx.n_nodes))
    z_nt = sp.csr_matrix((cx.n_nodes, cx.n_triangles))
    z_tn = sp.csr_matrix((cx.n_triangles, cx.n_nodes))
    z_ee = sp.csr_matrix((cx.n_edges, cx.n_edges))
    z_tt = sp.csr_matrix((cx.n_triangles, cx.n_triangles))
    D = sp.bmat([
        [z_nn, cx.B1, z_nt],
        [cx.B1.T, z_ee, cx.B2],
        [z_tn, cx.B2.T, z_tt],
    ], format="csr")
    return D


def _gf2_rank_from_columns(matrix: sp.csc_matrix) -> int:
    """Exact rank over GF(2), using Python integers as packed bit vectors."""
    basis: Dict[int, int] = {}
    for j in range(matrix.shape[1]):
        start, end = matrix.indptr[j], matrix.indptr[j + 1]
        rows = matrix.indices[start:end]
        value = 0
        for r in rows:
            value ^= (1 << int(r))
        while value:
            pivot = value.bit_length() - 1
            if pivot in basis:
                value ^= basis[pivot]
            else:
                basis[pivot] = value
                break
    return len(basis)


def betti_numbers(cx: SimplicialComplex) -> Tuple[int, int, int]:
    """Return (b0,b1,b2), computed over GF(2).

    b0 uses graph connected components. The boundary-matrix ranks are exact
    over GF(2), with b1 = E-rank(B1)-rank(B2), b2 = F-rank(B2).
    """
    if cx.n_nodes:
        b0 = int(connected_components(cx.adjacency, directed=False, return_labels=False))
    else:
        b0 = 0
    rank_b1 = cx.n_nodes - b0
    rank_b2 = _gf2_rank_from_columns(cx.B2.tocsc())
    b1 = cx.n_edges - rank_b1 - rank_b2
    b2 = cx.n_triangles - rank_b2
    return int(b0), int(b1), int(b2)


def _signal_on_simplices(
    scan: np.ndarray, cx: SimplicialComplex, kind: str, start: int, stop: int
) -> np.ndarray:
    """Create (N+E+F, batch) signal values for a contiguous time window."""
    x = np.asarray(scan, dtype=np.float64)
    n, e, f = cx.n_nodes, cx.n_edges, cx.n_triangles
    nodes = x[start:stop].T
    if kind == "cofluctuation":
        if e:
            edges = (x[start:stop, cx.edges[:, 0]] * x[start:stop, cx.edges[:, 1]]).T
        else:
            edges = np.zeros((0, stop - start), dtype=np.float64)
        if f:
            tri = (x[start:stop, cx.triangles[:, 0]] *
                   x[start:stop, cx.triangles[:, 1]] *
                   x[start:stop, cx.triangles[:, 2]]).T
        else:
            tri = np.zeros((0, stop - start), dtype=np.float64)
    elif kind == "flow":
        # Forward lead-lag edge flow; the final time point has no forward pair.
        nxt = x[np.minimum(np.arange(start, stop) + 1, x.shape[0] - 1)]
        cur = x[start:stop]
        if e:
            i, j = cx.edges[:, 0], cx.edges[:, 1]
            edges = (cur[:, i] * nxt[:, j] - cur[:, j] * nxt[:, i]).T
            edges[:, np.arange(start, stop) == x.shape[0] - 1] = 0.0
        else:
            edges = np.zeros((0, stop - start), dtype=np.float64)
        if f:
            a, b, c = cx.triangles.T
            future2 = x[np.minimum(np.arange(start, stop) + 2, x.shape[0] - 1)]
            # Orientation-sensitive three-step interaction on [a,b,c].
            tri = (cur[:, a] * nxt[:, b] * future2[:, c] -
                   cur[:, a] * nxt[:, c] * future2[:, b]).T
            tri[:, np.arange(start, stop) >= x.shape[0] - 2] = 0.0
        else:
            tri = np.zeros((0, stop - start), dtype=np.float64)
    else:
        raise ValueError("kind must be 'cofluctuation' or 'flow'")
    return np.vstack((nodes, edges, tri))


def _cheb_coefficients(func, degree: int) -> np.ndarray:
    """Chebyshev coefficients c with f(x) ~= sum_k c[k] T_k(x)."""
    m = max(2 * (degree + 1), 128)
    theta = np.pi * (np.arange(m) + 0.5) / m
    x = np.cos(theta)
    values = np.asarray(func(x), dtype=np.float64)
    coeff = np.empty(degree + 1, dtype=np.float64)
    for k in range(degree + 1):
        ck = (2.0 / m) * np.dot(values, np.cos(k * theta))
        coeff[k] = 0.5 * ck if k == 0 else ck
    return coeff


def _jackson_factors(degree: int) -> np.ndarray:
    n = degree + 2
    k = np.arange(degree + 1, dtype=float)
    alpha = np.pi / n
    return ((n - 1 - k) * np.cos(alpha * k) +
            np.sin(alpha * k) / np.tan(alpha)) / n


class DiracFeatureExtractor:
    """Signal-adaptive Chebyshev filter bank for the discrete Dirac operator.

    The band locations are learned without labels from the empirical Dirac
    spectral energy of a deterministic sample of the supplied fMRI signals.
    A Chebyshev-moment estimate avoids a full eigendecomposition. Each band
    yields an even filter; optional odd filters retain orientation-sensitive
    node/edge/triangle mixing. Filter responses are approximated by Chebyshev
    polynomials and applied using sparse matrix multiplications.
    """
    def __init__(
        self,
        cx: SimplicialComplex,
        kind: str = "cofluctuation",
        n_bands: int = 3,
        odd: bool = True,
        identity: bool = True,
        cheb_degree: int = 50,
    ):
        if kind not in ("cofluctuation", "flow"):
            raise ValueError("kind must be 'cofluctuation' or 'flow'")
        if int(n_bands) < 1:
            raise ValueError("n_bands must be >= 1")
        self.cx = cx
        self.kind = kind
        self.n_bands = int(n_bands)
        self.odd = bool(odd)
        self.identity = bool(identity)
        self.cheb_degree = int(cheb_degree)
        if self.cheb_degree < 2:
            raise ValueError("cheb_degree must be >= 2")
        self.D = dirac_operator(cx)
        self.rho = self._estimate_spectral_radius()
        self.D_scaled = (self.D / self.rho).tocsr()
        self.bank: List[Tuple[str, np.ndarray]] = []
        self.channel_names: List[str] = []
        self.band_centers = np.linspace(0.2, 0.9, self.n_bands)
        self.band_widths = np.full(self.n_bands, 0.25)
        self._build_bank()
        self.fitted = False
        self._build_node_pooling()

    @property
    def n_channels(self) -> int:
        return len(self.bank) * 3

    def _estimate_spectral_radius(self) -> float:
        if self.D.shape[0] == 0 or self.D.nnz == 0:
            return 1.0
        try:
            val = eigsh(self.D, k=1, which="LM", return_eigenvectors=False,
                        tol=1e-3, maxiter=max(1000, self.D.shape[0] * 2))
            rho = float(np.max(np.abs(val)))
        except Exception:
            # Infinity norm is a safe upper bound for a symmetric matrix.
            rho = float(np.asarray(np.abs(self.D).sum(axis=1)).max())
        return max(rho * 1.001, 1e-8)

    def _build_node_pooling(self):
        n, e, f = self.cx.n_nodes, self.cx.n_edges, self.cx.n_triangles
        if e:
            incidence = abs(self.cx.B1).tocsr()
            degree = np.asarray(incidence.sum(axis=1)).ravel()
            inv = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
            self.P_edge = (sp.diags(inv) @ incidence).tocsr()
        else:
            self.P_edge = sp.csr_matrix((n, 0))
        if f:
            rows, cols = self.cx.triangles.reshape(-1), np.repeat(np.arange(f), 3)
            incidence = sp.coo_matrix((np.ones(3 * f), (rows, cols)), shape=(n, f)).tocsr()
            degree = np.asarray(incidence.sum(axis=1)).ravel()
            inv = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
            self.P_triangle = (sp.diags(inv) @ incidence).tocsr()
        else:
            self.P_triangle = sp.csr_matrix((n, 0))

    def _adaptive_bands(self, signals: np.ndarray, max_samples: int = 96):
        S, T, N = signals.shape
        total = S * T
        take = min(total, max_samples)
        ids = np.linspace(0, total - 1, take, dtype=int)
        degree = self.cheb_degree
        moments = np.zeros(degree + 1, dtype=np.float64)
        used = 0
        for flat in ids:
            s, t = divmod(int(flat), T)
            vec = _signal_on_simplices(signals[s], self.cx, self.kind, t, t + 1)[:, 0]
            norm2 = float(np.dot(vec, vec))
            if norm2 <= 1e-14 or not np.isfinite(norm2):
                continue
            v0 = vec
            moments[0] += 1.0
            v1 = self.D_scaled @ v0
            if degree >= 1:
                moments[1] += float(np.dot(v0, v1) / norm2)
            for k in range(2, degree + 1):
                v2 = 2.0 * (self.D_scaled @ v1) - v0
                moments[k] += float(np.dot(vec, v2) / norm2)
                v0, v1 = v1, v2
            used += 1
        if used == 0:
            return
        moments /= used
        # Jackson-damped reconstruction of the signal-weighted spectral density.
        damped = moments * _jackson_factors(degree)
        grid = np.linspace(-0.995, 0.995, 2049)
        # Evaluate sum_k (2-delta_k0) mu_k g_k T_k(x).
        density_poly = np.polynomial.chebyshev.chebval(
            grid, np.r_[damped[0], 2.0 * damped[1:]]
        )
        density = np.maximum(density_poly, 0.0) / (np.pi * np.sqrt(1.0 - grid ** 2))
        pos = grid[grid >= 0]
        dens_pos = density[grid >= 0] + density[grid <= 0][::-1][:len(pos)]
        # Use a monotone absolute-spectrum CDF; numerical negatives are clipped.
        weights = np.maximum(dens_pos, 0.0)
        if not np.isfinite(weights).all() or weights.sum() <= 1e-12:
            return
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]
        quantiles = (np.arange(self.n_bands) + 0.5) / self.n_bands
        centers = np.interp(quantiles, cdf, pos)
        # Widths are based on neighboring adaptive quantiles, with a stable floor.
        edges_q = np.linspace(0.0, 1.0, self.n_bands + 1)
        q_edges = np.interp(edges_q, cdf, pos)
        widths = np.maximum((q_edges[1:] - q_edges[:-1]) * 0.75, 0.04)
        self.band_centers = np.clip(centers, 0.015, 0.99)
        self.band_widths = np.clip(widths, 0.035, 0.5)

    def _build_bank(self):
        bank: List[Tuple[str, np.ndarray]] = []
        if self.identity:
            coeff = np.zeros(self.cheb_degree + 1, dtype=np.float64)
            coeff[0] = 1.0
            bank.append(("identity", coeff))
        for b, (center, width) in enumerate(zip(self.band_centers, self.band_widths)):
            def even(x, c=float(center), w=float(width)):
                return np.exp(-0.5 * ((np.abs(x) - c) / w) ** 2)
            bank.append((f"even_band_{b + 1}", _cheb_coefficients(even, self.cheb_degree)))
            if self.odd:
                def odd_fn(x, c=float(center), w=float(width)):
                    return np.sign(x) * np.exp(-0.5 * ((np.abs(x) - c) / w) ** 2)
                bank.append((f"odd_band_{b + 1}", _cheb_coefficients(odd_fn, self.cheb_degree)))
        self.bank = bank
        self.channel_names = [f"{name}_{order}" for name, _ in bank
                              for order in ("node", "edge", "triangle")]

    def fit(self, signals: np.ndarray):
        signals = np.asarray(signals)
        if signals.ndim != 3 or signals.shape[2] != self.cx.n_nodes:
            raise ValueError(
                f"signals must have shape (scans,timepoints,{self.cx.n_nodes}), got {signals.shape}"
            )
        self._adaptive_bands(signals)
        self._build_bank()
        self.fitted = True
        return self

    def apply(self, X: np.ndarray, coeff: np.ndarray) -> np.ndarray:
        """Apply one Chebyshev filter to a (Dirac-dimension, batch) matrix."""
        X = np.asarray(X, dtype=np.float64)
        if len(coeff) != self.cheb_degree + 1:
            raise ValueError("filter coefficient length does not match cheb_degree")
        out = coeff[0] * X
        if self.cheb_degree == 0:
            return out
        t0 = X
        t1 = self.D_scaled @ X
        out = out + coeff[1] * t1
        for k in range(2, self.cheb_degree + 1):
            t2 = 2.0 * (self.D_scaled @ t1) - t0
            out = out + coeff[k] * t2
            t0, t1 = t1, t2
        return np.asarray(out)


def dirac_features(
    signals: np.ndarray,
    extractor: DiracFeatureExtractor,
    verbose: bool = True,
    chunk_timepoints: int = 32,
    standardize: bool = True,
) -> np.ndarray:
    """Compute node-aligned Dirac features with shape (S,T,N,C_dirac).

    For every spectral filter, the filtered node signal is retained directly;
    edge and triangle signals are averaged over incident simplices to project
    them back onto the ROI/node axis. Channels are standardized across the
    cohort to be numerically compatible with the existing scattering channels.
    """
    x = np.asarray(signals, dtype=np.float32)
    if x.ndim != 3 or x.shape[2] != extractor.cx.n_nodes:
        raise ValueError(f"expected signals (S,T,{extractor.cx.n_nodes}), got {x.shape}")
    if not extractor.fitted:
        extractor.fit(x)
    S, T, N = x.shape
    C = extractor.n_channels
    output = np.zeros((S, T, N, C), dtype=np.float32)
    E, F = extractor.cx.n_edges, extractor.cx.n_triangles
    batch_size = max(1, int(chunk_timepoints))
    for s in range(S):
        for start in range(0, T, batch_size):
            stop = min(T, start + batch_size)
            X = _signal_on_simplices(x[s], extractor.cx, extractor.kind, start, stop)
            channel = 0
            for _, coeff in extractor.bank:
                Y = extractor.apply(X, coeff)
                node = Y[:N]
                edge = Y[N:N + E]
                tri = Y[N + E:N + E + F]
                edge_node = extractor.P_edge @ edge
                tri_node = extractor.P_triangle @ tri
                # Shape (time, ROI, 3): node, incident-edge mean, incident-triangle mean.
                output[s, start:stop, :, channel:channel + 3] = np.stack(
                    (node.T, np.asarray(edge_node).T, np.asarray(tri_node).T), axis=-1
                ).astype(np.float32, copy=False)
                channel += 3
        if verbose:
            print(f"Dirac features: completed scan {s + 1}/{S}")
    if standardize:
        # Per-channel cohort z-scoring mirrors the scattering dataset's scaling.
        mean = output.mean(axis=(0, 1, 2), keepdims=True)
        std = output.std(axis=(0, 1, 2), keepdims=True)
        output = (output - mean) / np.maximum(std, 1e-6)
        output = np.nan_to_num(output, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return output


class _DiracAugmentedDataset:
    """Transparent wrapper that concatenates Dirac channels in dataset samples.

    The base Neurospectrum dataset remains untouched. Its `__getitem__` output
    is recursively inspected for a scattering feature tensor in either
    (T,N,C), (N,C), (T,N*C), or (N*C,) layout. The corresponding Dirac slice is
    concatenated along the feature/channel dimension. Other sample fields
    (T-PHATE targets, groups, labels, etc.) are passed through unchanged.
    """
    def __init__(self, base, dirac: np.ndarray):
        self.base = base
        self.dirac = np.asarray(dirac, dtype=np.float32)
        if self.dirac.ndim != 4:
            raise ValueError("dirac_raw must have shape (scans,timepoints,nodes,channels)")
        if len(base) != self.dirac.shape[0]:
            raise ValueError(f"dataset has {len(base)} scans but Dirac tensor has {self.dirac.shape[0]}")
        self.n_nodes = int(base.n_nodes)
        self.scattering_n_channels = int(base.n_channels)
        self.dirac_n_channels = int(self.dirac.shape[-1])
        self.n_channels = self.scattering_n_channels + self.dirac_n_channels
        self.input_dim = self.n_nodes * self.n_channels
        self._old_input_dim = int(getattr(base, "input_dim", self.n_nodes * self.scattering_n_channels))
        self._matched_feature = False

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        if name in {"base", "dirac", "n_nodes", "n_channels", "input_dim",
                    "scattering_n_channels", "dirac_n_channels", "_old_input_dim"}:
            raise AttributeError(name)
        return getattr(self.base, name)

    
    def _append(self, obj, scan_idx: int):
        """Append Dirac channels to a RecordingBatch or nested sample.
    
        Neurospectrum's RecordingBatch stores scattering features in
        its .coefficients attribute, with shape (T, N, C).
        Other fields, including distances, target, and index, are preserved.
        """
        import copy
        import torch
        from dataclasses import is_dataclass, replace
    
        # Handle Neurospectrum RecordingBatch objects first.
        if hasattr(obj, "coefficients"):
            coefficients = obj.coefficients
    
            if not isinstance(coefficients, (torch.Tensor, np.ndarray)):
                return obj
    
            shape = tuple(coefficients.shape)
    
            if len(shape) != 3:
                raise ValueError(
                    f"Expected RecordingBatch.coefficients with shape (T,N,C), "
                    f"but received {shape}"
                )
    
            if shape[1] != self.n_nodes or shape[2] != self.scattering_n_channels:
                raise ValueError(
                    f"Unexpected scattering coefficient shape {shape}. "
                    f"Expected (T,{self.n_nodes},{self.scattering_n_channels})."
                )
    
            d = self.dirac[scan_idx]
    
            if tuple(d.shape[:2]) != tuple(shape[:2]):
                raise ValueError(
                    f"Dirac feature shape {tuple(d.shape)} does not match "
                    f"scattering time/node dimensions {shape[:2]}."
                )
    
            if isinstance(coefficients, torch.Tensor):
                d = torch.as_tensor(
                    d,
                    dtype=coefficients.dtype,
                    device=coefficients.device
                )
                new_coefficients = torch.cat(
                    (coefficients, d), dim=-1
                )
            else:
                new_coefficients = np.concatenate(
                    (coefficients, d), axis=-1
                )
    
            self._matched_feature = True
    
            # Reconstruct the RecordingBatch while preserving all other fields.
            if hasattr(obj, "_replace"):
                # NamedTuple-style objects
                return obj._replace(coefficients=new_coefficients)
    
            if is_dataclass(obj):
                # Dataclass-style objects
                return replace(obj, coefficients=new_coefficients)
    
            # Generic object fallback
            result = copy.copy(obj)
            setattr(result, "coefficients", new_coefficients)
            return result
    
        # Retain support for dictionaries and nested containers.
        if isinstance(obj, dict):
            return {k: self._append(v, scan_idx) for k, v in obj.items()}
    
        if isinstance(obj, tuple):
            return tuple(self._append(v, scan_idx) for v in obj)
    
        if isinstance(obj, list):
            return [self._append(v, scan_idx) for v in obj]
    
        # Support standalone tensors and arrays.
        is_tensor = isinstance(obj, torch.Tensor)
        is_array = isinstance(obj, np.ndarray)
    
        if not (is_tensor or is_array):
            return obj
    
        shape = tuple(obj.shape)
        d = self.dirac[scan_idx]
    
        if len(shape) >= 2 and shape[-2] == self.n_nodes and shape[-1] == self.scattering_n_channels:
            d_use = d if len(shape) >= 3 else d[0]
    
            if tuple(d_use.shape[:-1]) != shape[:-1]:
                return obj
    
            self._matched_feature = True
    
            if is_tensor:
                d_use = torch.as_tensor(
                    d_use, dtype=obj.dtype, device=obj.device
                )
                return torch.cat((obj, d_use), dim=-1)
    
            return np.concatenate((obj, d_use), axis=-1)
    
        if len(shape) >= 1 and shape[-1] == self._old_input_dim:
            d_flat = d.reshape(d.shape[0], -1)
    
            if len(shape) == 1:
                d_flat = d_flat[0]
    
            if tuple(d_flat.shape[:-1]) != shape[:-1]:
                return obj
    
            self._matched_feature = True
    
            if is_tensor:
                d_flat = torch.as_tensor(
                    d_flat, dtype=obj.dtype, device=obj.device
                )
                return torch.cat((obj, d_flat), dim=-1)
    
            return np.concatenate((obj, d_flat), axis=-1)
    
        return obj


    def __getitem__(self, idx):
        self._matched_feature = False
        item = self.base[idx]
        result = self._append(item, int(idx))
        if not self._matched_feature:
            raise RuntimeError(
                "Could not find the scattering feature tensor in ScatteringTrajectoryDataset.__getitem__. "
                "Expected (T,N,C), (N,C), (T,N*C), or (N*C). Inspect the base dataset's __getitem__ "
                "and update _DiracAugmentedDataset._append to match its feature key/layout."
            )
        return result

    def subset(self, indices):
        idx = np.asarray(indices, dtype=int)
        base_subset = self.base.subset(idx)
        return _DiracAugmentedDataset(base_subset, self.dirac[idx])


def augment_dataset_with_dirac(dataset, dirac_raw: np.ndarray):
    """Return a dataset wrapper that appends Dirac channels to scattering.

    The original dataset and its scattering transform are not modified. The
    returned object preserves the base dataset's metadata and subset behavior,
    while exposing updated n_channels/input_dim and concatenated samples.
    """
    dirac = np.asarray(dirac_raw, dtype=np.float32)
    if dirac.ndim != 4:
        raise ValueError(f"dirac_raw must be (S,T,N,C), got {dirac.shape}")
    if dirac.shape[2] != int(dataset.n_nodes):
        raise ValueError(f"Dirac node count {dirac.shape[2]} != dataset.n_nodes {dataset.n_nodes}")
    return _DiracAugmentedDataset(dataset, dirac)
