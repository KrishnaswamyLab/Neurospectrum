"""T-PHATE: dual-view (data + time) diffusion geometry -- paper Appendix A.

Two diffusion operators are built over the timepoints of a recording:

``P_D``
    similarity between timepoints from their (scattering) feature vectors,
    using the density-normalized anisotropic kernel of diffusion maps;
``P_T``
    temporal dependency from the autocorrelation function of the signal,
    truncated at the lag where the autocorrelation first crosses zero.

They are alternated into a dual-view operator ``P = P_D P_T`` whose ``t_D``-step
potential distances

    D_diff(i, j) = || log P^t(i, .) - log P^t(j, .) ||_2

define the geometry the latent trajectory is asked to respect.  In Neurospectrum
these distances are *not* embedded and used as features -- they are the target
of a regularization term on the autoencoder latent space (see
:mod:`neurospectrum.temporal.losses`).  The MDS embedding is retained only for
visualization and as an ablation baseline.

Only numpy / scipy / scikit-learn are required; the reference TPHATE package is
not a dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from neurospectrum.config import TPHATEConfig

_EPS = 1e-7


def pairwise_distances(x: np.ndarray) -> np.ndarray:
    """Euclidean distances between the rows of ``x``."""
    x = np.asarray(x, dtype=np.float64)
    sq = (x ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * x @ x.T
    np.maximum(d2, 0.0, out=d2)
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def alpha_decay_kernel(
    distances: np.ndarray, knn: int = 5, decay: int = 40, anisotropy: float = 1.0
) -> np.ndarray:
    """Adaptive-bandwidth kernel with density normalization.

    The bandwidth at each point is its distance to the ``knn``-th neighbour, so
    the kernel adapts to local sampling density; ``decay`` is the exponent of
    the alpha-decay kernel (``decay=2`` recovers a Gaussian).  The result is
    then density-normalized as in Eq. (A.1),

        K(x, y) = G(x, y) / (||G(x, .)||_1^a ||G(y, .)||_1^a)

    with ``a = anisotropy``; ``a = 0`` leaves the kernel untouched and ``a = 1``
    fully removes the effect of sampling density.
    """
    distances = np.asarray(distances, dtype=np.float64)
    n = distances.shape[0]
    k = int(np.clip(knn, 1, max(n - 1, 1)))

    ordered = np.sort(distances, axis=1)
    bandwidth = ordered[:, k]  # column 0 is the self-distance
    bandwidth = np.maximum(bandwidth, _EPS)

    scaled_rows = distances / bandwidth[:, None]
    kernel = 0.5 * (
        np.exp(-(scaled_rows ** decay)) + np.exp(-(scaled_rows.T ** decay))
    )

    if anisotropy:
        density = kernel.sum(axis=1)
        density = np.maximum(density, _EPS) ** anisotropy
        kernel = kernel / np.outer(density, density)
    return kernel


def row_normalize(matrix: np.ndarray) -> np.ndarray:
    """Turn an affinity matrix into a row-stochastic transition matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    totals = matrix.sum(axis=1, keepdims=True)
    out = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
    # Rows that are entirely zero become self-transitions.
    empty = (totals.ravel() <= 0)
    if empty.any():
        out[empty] = 0.0
        out[empty, np.flatnonzero(empty)] = 1.0
    return out


def data_diffusion_operator(
    features: np.ndarray, knn: int = 5, decay: int = 40, anisotropy: float = 1.0
) -> np.ndarray:
    """``P_D``: diffusion over the timepoints' feature vectors."""
    return row_normalize(
        alpha_decay_kernel(
            pairwise_distances(features), knn=knn, decay=decay, anisotropy=anisotropy
        )
    )


def autocorrelation_function(signal: np.ndarray, max_lag: Optional[int] = None) -> np.ndarray:
    """Autocorrelation of a ``(T, M)`` signal, averaged over the ``M`` features.

    Returns ``c[0..L]`` with ``c[0] = 1``.
    """
    signal = np.asarray(signal, dtype=np.float64)
    n_timepoints = signal.shape[0]
    n_lags = n_timepoints - 1 if max_lag is None else int(min(max_lag, n_timepoints - 1))

    centered = signal - signal.mean(axis=0, keepdims=True)
    denominator = (centered ** 2).sum(axis=0)
    valid = denominator > _EPS
    if not valid.any():
        return np.zeros(n_lags + 1)

    centered = centered[:, valid]
    denominator = denominator[valid]

    acf = np.empty((n_lags + 1, centered.shape[1]))
    for lag in range(n_lags + 1):
        if lag == 0:
            numerator = denominator
        else:
            numerator = (centered[lag:] * centered[:-lag]).sum(axis=0)
        acf[lag] = numerator / denominator
    return np.nanmean(acf, axis=1)


def temporal_diffusion_operator(
    signal: np.ndarray,
    max_lag: Optional[int] = None,
    smooth_window: int = 1,
) -> Tuple[np.ndarray, int]:
    """``P_T``: affinity between timepoints from the autocorrelation function.

    ``A(i, j) = c(|i - j|)`` for ``0 < |i - j| < l_max`` and 0 otherwise, where
    ``l_max`` is the first zero crossing of the (optionally smoothed)
    autocorrelation.  Returns the row-normalized operator and ``l_max``.
    """
    signal = np.asarray(signal, dtype=np.float64)
    n_timepoints = signal.shape[0]
    acf = autocorrelation_function(signal, max_lag=None)

    if smooth_window > 1:
        kernel = np.ones(smooth_window) / smooth_window
        acf = np.convolve(acf, kernel, mode="same")

    negative = np.flatnonzero(acf < 0)
    dropoff = int(negative[0]) if negative.size else len(acf)
    if max_lag is not None:
        dropoff = int(min(dropoff, max_lag))
    dropoff = int(np.clip(dropoff, 2, n_timepoints))

    lags = np.abs(np.subtract.outer(np.arange(n_timepoints), np.arange(n_timepoints)))
    affinity = np.where((lags > 0) & (lags < dropoff), acf[np.minimum(lags, len(acf) - 1)], 0.0)
    affinity = np.clip(affinity, 0.0, None)
    return row_normalize(affinity), dropoff


def von_neumann_entropy(operator: np.ndarray, t_max: int = 100) -> np.ndarray:
    """Spectral entropy of ``P^t`` for ``t = 1 .. t_max``."""
    eigenvalues = np.linalg.svd(np.asarray(operator, dtype=np.float64), compute_uv=False)
    entropy = np.empty(t_max)
    powered = eigenvalues.copy()
    for t in range(t_max):
        total = powered.sum()
        prob = powered / total if total > 0 else np.full_like(powered, 1.0 / len(powered))
        prob = prob + np.finfo(float).eps
        entropy[t] = -np.sum(prob * np.log(prob))
        powered = powered * eigenvalues
    return entropy


def find_knee_point(curve: np.ndarray) -> int:
    """Index of the knee: the point furthest from the chord of the curve."""
    curve = np.asarray(curve, dtype=np.float64)
    n = len(curve)
    if n < 3:
        return 0
    x = np.arange(n, dtype=np.float64)
    x0, y0, x1, y1 = x[0], curve[0], x[-1], curve[-1]
    denominator = np.hypot(y1 - y0, x1 - x0)
    if denominator <= 0:
        return 0
    distance = np.abs((y1 - y0) * x - (x1 - x0) * curve + x1 * y0 - y1 * x0) / denominator
    return int(np.argmax(distance))


def optimal_diffusion_time(operator: np.ndarray, t_max: int = 100) -> int:
    """Select ``t_D`` from the knee of the von Neumann entropy curve."""
    entropy = von_neumann_entropy(operator, t_max=t_max)
    return int(max(1, find_knee_point(entropy) + 1))


def potential_distances(operator: np.ndarray, t: int) -> np.ndarray:
    """Log-potential (T-PHATE) distances of Eq. (A.3)."""
    powered = np.linalg.matrix_power(np.asarray(operator, dtype=np.float64), int(t))
    potential = np.log(powered + _EPS)
    return pairwise_distances(potential)


@dataclass
class TPHATEResult:
    """Everything the temporal module needs from a single recording."""

    #: (T, T) T-PHATE diffusion distances used as the regularization target
    distances: np.ndarray
    #: dual-view diffusion operator P = P_D P_T
    operator: np.ndarray
    #: selected diffusion time
    t_diffusion: int
    #: first zero crossing of the autocorrelation function
    dropoff: int
    #: (T, n_components) MDS embedding -- visualization / ablation only
    embedding: Optional[np.ndarray] = None


class TPHATE:
    """Compute the T-PHATE geometry of one recording.

    Parameters
    ----------
    config:
        :class:`~neurospectrum.config.TPHATEConfig`; fields may be overridden
        with keyword arguments.

    Examples
    --------
    >>> geometry = TPHATE().fit(features)          # features: (T, M)
    >>> geometry.distances.shape                   # doctest: +SKIP
    (T, T)
    """

    def __init__(self, config: Optional[TPHATEConfig] = None, **overrides) -> None:
        config = config or TPHATEConfig()
        for key, value in overrides.items():
            setattr(config, key, value)
        self.config = config

    def fit(
        self,
        features: np.ndarray,
        signal: Optional[np.ndarray] = None,
        embed: bool = False,
    ) -> TPHATEResult:
        """Build the dual-view operator and its potential distances.

        Parameters
        ----------
        features:
            ``(T, M)`` representation of each timepoint.  In the full pipeline
            these are the (flattened) scattering coefficients.
        signal:
            Series used for the autocorrelation view.  Defaults to ``features``;
            pass the raw node signal to measure temporal dependency on the
            unfiltered data.
        embed:
            Also compute the metric-MDS embedding (visualization only).
        """
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2:
            raise ValueError(f"expected (T, M) features, got shape {features.shape}")
        signal = features if signal is None else np.asarray(signal, dtype=np.float64)

        cfg = self.config
        data_operator = data_diffusion_operator(
            features, knn=cfg.knn, decay=cfg.decay, anisotropy=cfg.anisotropy
        )
        time_operator, dropoff = temporal_diffusion_operator(
            signal, max_lag=cfg.max_lag
        )

        if np.allclose(time_operator, np.eye(time_operator.shape[0])):
            # No usable temporal dependency: fall back to plain PHATE.
            operator = data_operator
        else:
            operator = row_normalize(data_operator @ time_operator)

        t_diffusion = (
            int(cfg.t_diffusion)
            if cfg.t_diffusion is not None
            else optimal_diffusion_time(operator, t_max=cfg.t_max)
        )

        distances = potential_distances(operator, t_diffusion)
        if cfg.normalize_distances:
            scale = distances.mean()
            if scale > 0:
                distances = distances / scale

        embedding = None
        if embed:
            embedding = self._embed(operator, t_diffusion)

        return TPHATEResult(
            distances=distances,
            operator=operator,
            t_diffusion=t_diffusion,
            dropoff=dropoff,
            embedding=embedding,
        )

    def _embed(self, operator: np.ndarray, t_diffusion: int) -> np.ndarray:
        from sklearn.manifold import MDS

        powered = np.linalg.matrix_power(operator, t_diffusion)
        potential = np.log(powered + _EPS)
        mds = MDS(
            n_components=self.config.n_components,
            dissimilarity="precomputed",
            normalized_stress="auto",
            random_state=0,
        )
        return mds.fit_transform(pairwise_distances(potential))

    def fit_transform(self, features: np.ndarray, signal: Optional[np.ndarray] = None) -> np.ndarray:
        """Return the T-PHATE coordinates (used for visualization / ablations)."""
        result = self.fit(features, signal=signal, embed=True)
        assert result.embedding is not None
        return result.embedding


def tphate_distance_matrices(
    features: np.ndarray,
    signals: Optional[np.ndarray] = None,
    config: Optional[TPHATEConfig] = None,
    verbose: bool = False,
) -> np.ndarray:
    """Pre-compute one ``(T, T)`` distance matrix per recording.

    ``features`` is ``(S, T, M)``; ``signals`` optionally ``(S, T, N)``.  The
    result is stacked as ``(S, T, T)`` and is what the training loop consumes.
    """
    features = np.asarray(features)
    if features.ndim != 3:
        raise ValueError(f"expected (S, T, M) features, got shape {features.shape}")

    model = TPHATE(config)
    matrices = []
    for index, sequence in enumerate(features):
        signal = None if signals is None else np.asarray(signals[index])
        result = model.fit(sequence, signal=signal)
        matrices.append(result.distances.astype(np.float32))
        if verbose:
            print(
                f"  [{index + 1}/{len(features)}] t_D={result.t_diffusion} "
                f"lag_max={result.dropoff}"
            )
    return np.stack(matrices)


__all__ = [
    "TPHATE",
    "TPHATEResult",
    "tphate_distance_matrices",
    "data_diffusion_operator",
    "temporal_diffusion_operator",
    "autocorrelation_function",
    "alpha_decay_kernel",
    "potential_distances",
    "von_neumann_entropy",
    "optimal_diffusion_time",
    "find_knee_point",
    "pairwise_distances",
    "row_normalize",
]
