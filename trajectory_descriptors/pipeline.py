"""Turn latent trajectories into fixed-length descriptor vectors.

This is the entry point of the descriptor codebase: given the latent
trajectories produced by the trained Neurospectrum autoencoder, compute the
geometric and topological summaries of the paper -- curvature, path signatures,
Betti curves, and (optionally) a recurrent embedding -- and assemble them into a
feature matrix for downstream classification or regression.

The descriptor set is modular: any subset can be enabled, which is exactly the
ablation reported in Table D.4.

Example
-------
>>> features = extract_descriptors(trajectories)          # (S, T, d) -> dict
>>> matrix, names = build_feature_matrix(features)        # (S, F)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from trajectory_descriptors.curvature import circle_fit_curvature, curvature_summary
from trajectory_descriptors.path_signature import path_signature_numpy, signature_dim
from trajectory_descriptors.persistence import topological_features


@dataclass
class DescriptorSettings:
    """Standalone settings for the descriptor stage.

    Mirrors :class:`neurospectrum.config.DescriptorConfig` so that the
    descriptor codebase can be used without importing the model package.
    """

    use_curvature: bool = True
    use_path_signature: bool = True
    use_betti: bool = True
    use_rnn: bool = False
    curvature_window_frac: float = 0.05
    curvature_summary_bins: int = 16
    signature_depth: int = 3
    signature_dim: Optional[int] = 3
    betti_max_dim: int = 1
    betti_resolution: int = 64
    betti_max_points: Optional[int] = 500
    #: shared filtration ceiling for the Betti curves; ``None`` estimates it
    #: from the data so that curves are comparable across recordings
    betti_max_filtration: Optional[float] = None

    @classmethod
    def from_config(cls, config) -> "DescriptorSettings":
        """Build from a :class:`neurospectrum.config.DescriptorConfig`."""
        return cls(
            use_curvature=config.use_curvature,
            use_path_signature=config.use_path_signature,
            use_betti=config.use_betti,
            use_rnn=config.use_rnn,
            curvature_window_frac=config.curvature_window_frac,
            curvature_summary_bins=config.curvature_summary_bins,
            signature_depth=config.signature_depth,
            signature_dim=config.signature_dim,
            betti_max_dim=config.betti_max_dim,
            betti_resolution=config.betti_resolution,
        )


def _project(trajectory: np.ndarray, n_components: Optional[int]) -> np.ndarray:
    """PCA-project a trajectory, as the paper does before curvature / signatures."""
    if n_components is None or trajectory.shape[1] <= n_components:
        return trajectory
    centered = trajectory - trajectory.mean(axis=0, keepdims=True)
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    return centered @ components[:n_components].T


def _estimate_max_filtration(trajectories: np.ndarray, quantile: float = 0.9) -> float:
    """A filtration ceiling shared by every recording.

    Betti curves are only comparable across recordings when they are evaluated
    on the same grid, so the ceiling is estimated once from the pooled pairwise
    distances instead of per trajectory.
    """
    scales = []
    for trajectory in trajectories:
        points = np.asarray(trajectory, dtype=np.float64)
        if points.shape[0] > 200:
            points = points[np.linspace(0, points.shape[0] - 1, 200).astype(int)]
        sq = (points ** 2).sum(axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * points @ points.T, 0.0)
        scales.append(np.sqrt(d2).max())
    return float(np.quantile(scales, quantile)) if scales else 1.0


def extract_descriptors(
    trajectories: np.ndarray,
    settings: Optional[DescriptorSettings] = None,
    rnn_embeddings: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute descriptors for every latent trajectory.

    Parameters
    ----------
    trajectories:
        ``(S, T, d)`` latent trajectories, one per recording.
    rnn_embeddings:
        Optional ``(S, H)`` embeddings from
        :class:`~trajectory_descriptors.rnn.RNNSummary`; the recurrent summary
        is learned rather than computed, so it is passed in.

    Returns
    -------
    ``{descriptor_name: (S, F_name) array}``, plus ``curvature_profiles`` and
    ``betti_curves`` for plotting.
    """
    settings = settings or DescriptorSettings()
    trajectories = np.asarray(trajectories, dtype=np.float64)
    if trajectories.ndim != 3:
        raise ValueError(
            f"expected (S, T, d) trajectories, got shape {trajectories.shape}"
        )

    features: Dict[str, List[np.ndarray]] = {}
    profiles: List[np.ndarray] = []

    max_filtration = settings.betti_max_filtration
    if settings.use_betti and max_filtration is None:
        max_filtration = _estimate_max_filtration(trajectories)

    for index, trajectory in enumerate(trajectories):
        projected = _project(trajectory, settings.signature_dim)

        if settings.use_curvature:
            profile = circle_fit_curvature(
                projected, window_frac=settings.curvature_window_frac
            )
            profiles.append(profile)
            features.setdefault("curvature", []).append(
                curvature_summary(profile, n_bins=settings.curvature_summary_bins)
            )

        if settings.use_path_signature:
            features.setdefault("path_signature", []).append(
                path_signature_numpy(projected, depth=settings.signature_depth)
            )

        if settings.use_betti:
            features.setdefault("betti", []).append(
                topological_features(
                    trajectory,
                    max_dim=settings.betti_max_dim,
                    resolution=settings.betti_resolution,
                    max_filtration=max_filtration,
                    max_points=settings.betti_max_points,
                )
            )

        if verbose and (index + 1) % 10 == 0:
            print(f"  descriptors {index + 1}/{len(trajectories)}")

    output = {name: np.stack(values).astype(np.float32) for name, values in features.items()}
    if profiles:
        output["curvature_profiles"] = np.stack(profiles).astype(np.float32)
    if rnn_embeddings is not None:
        output["rnn"] = np.asarray(rnn_embeddings, dtype=np.float32)
    return output


#: descriptor blocks, in the order they are concatenated
FEATURE_BLOCKS: Tuple[str, ...] = ("curvature", "path_signature", "betti", "rnn")


def standardize_columns(
    reference: np.ndarray, *others: np.ndarray, tol: float = 1e-6
) -> Tuple[np.ndarray, ...]:
    """Z-score columns using the statistics of ``reference``.

    Descriptor blocks routinely contain columns that are constant, or nearly so,
    over a given set of recordings -- e.g. a Betti curve evaluated past the
    largest death time.  Dividing those by their (tiny) standard deviation
    amplifies unseen values by many orders of magnitude, so columns whose
    reference standard deviation is negligible relative to their own scale are
    zeroed out instead: they carry no signal to learn from.

    Returns the standardized ``reference`` followed by each of ``others``.
    """
    reference = np.asarray(reference, dtype=np.float64)
    mean = reference.mean(axis=0)
    std = reference.std(axis=0)
    degenerate = std <= tol * np.maximum(np.abs(mean), 1.0)
    divisor = np.where(degenerate, 1.0, std)

    def apply(values: np.ndarray) -> np.ndarray:
        out = (np.asarray(values, dtype=np.float64) - mean) / divisor
        out[:, degenerate] = 0.0
        return out.astype(np.float32)

    return (apply(reference), *(apply(other) for other in others))


def build_feature_matrix(
    descriptors: Dict[str, np.ndarray],
    blocks: Optional[Sequence[str]] = None,
    standardize: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """Concatenate descriptor blocks into a single ``(S, F)`` matrix.

    Non-finite entries (e.g. curvature of a degenerate segment) are replaced by
    zeros so downstream estimators never see NaNs.

    Returns the matrix and the per-column block names.
    """
    blocks = tuple(blocks) if blocks is not None else FEATURE_BLOCKS
    parts, names = [], []
    for block in blocks:
        if block not in descriptors:
            continue
        values = np.asarray(descriptors[block], dtype=np.float64)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        if standardize:
            (values,) = standardize_columns(values)
        parts.append(values)
        names.extend([f"{block}_{i}" for i in range(values.shape[1])])

    if not parts:
        raise ValueError(f"none of the requested blocks {blocks} are present")
    return np.concatenate(parts, axis=1).astype(np.float32), names


def descriptor_dims(
    latent_dim: int, settings: Optional[DescriptorSettings] = None
) -> Dict[str, int]:
    """Feature width contributed by each descriptor block."""
    settings = settings or DescriptorSettings()
    projected = min(latent_dim, settings.signature_dim or latent_dim)
    dims: Dict[str, int] = {}
    if settings.use_curvature:
        dims["curvature"] = settings.curvature_summary_bins + 4
    if settings.use_path_signature:
        dims["path_signature"] = signature_dim(projected, settings.signature_depth)
    if settings.use_betti:
        dims["betti"] = (settings.betti_max_dim + 1) * (settings.betti_resolution + 6)
    return dims


__all__ = [
    "DescriptorSettings",
    "extract_descriptors",
    "build_feature_matrix",
    "descriptor_dims",
    "FEATURE_BLOCKS",
]
