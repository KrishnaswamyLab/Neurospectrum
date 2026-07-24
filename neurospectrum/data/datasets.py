"""Datasets bridging simulated / recorded activity and the temporal module.

A *recording* is one sequence of graph signals ``(T, N)`` with an associated
target (the Kuramoto coupling strength, a stimulus label, a diagnosis, ...).
The dataset pre-computes, per recording,

* the scattering coefficients ``(T, N, C)``, and
* the ``(T, T)`` T-PHATE distance matrix used to regularize the latent space.

Both are fixed inputs to stage-1 training: the attention weights modulate the
coefficients *inside* the model, while the regularization target is derived from
the unweighted coefficients, as in the paper ("[the T-PHATE term] can be
precomputed and stored").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from neurospectrum.config import ScatteringConfig, TPHATEConfig
from neurospectrum.spatial.scattering import GraphScattering
from neurospectrum.temporal.tphate import tphate_distance_matrices


@dataclass
class RecordingBatch:
    """One recording as consumed by the training loop."""

    coefficients: torch.Tensor  # (T, N, C)
    distances: torch.Tensor  # (T, T)
    target: torch.Tensor  # scalar or (K,)
    index: int


class ScatteringTrajectoryDataset(Dataset):
    """Recordings represented by their scattering coefficients.

    Parameters
    ----------
    signals:
        ``(S, T, N)`` graph signals.
    adjacency:
        ``(N, N)`` adjacency matrix of the graph.
    targets:
        ``(S,)`` or ``(S, K)`` downstream targets.
    groups:
        ``(S,)`` group id used to keep related recordings (e.g. replicates of
        the same coupling value, or all runs of one subject) in the same
        cross-validation fold.
    compute_tphate:
        Set to ``False`` to skip the (quadratic) distance computation when the
        dataset is only used for descriptor extraction or inference.
    standardize:
        Z-score the coefficients across timepoints using statistics pooled over
        the whole dataset.
    """

    def __init__(
        self,
        signals: np.ndarray,
        adjacency: np.ndarray,
        targets: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
        scattering_config: Optional[ScatteringConfig] = None,
        tphate_config: Optional[TPHATEConfig] = None,
        compute_tphate: bool = True,
        standardize: bool = True,
        verbose: bool = False,
    ) -> None:
        signals = np.asarray(signals, dtype=np.float32)
        if signals.ndim != 3:
            raise ValueError(f"expected (S, T, N) signals, got shape {signals.shape}")

        self.signals = signals
        self.adjacency = np.asarray(adjacency, dtype=np.float32)
        self.scattering = GraphScattering(self.adjacency, scattering_config)
        self.n_nodes = self.scattering.n_nodes
        self.n_channels = self.scattering.n_channels

        if verbose:
            print(
                f"Computing scattering coefficients for {len(signals)} recordings "
                f"({self.n_nodes} nodes x {self.n_channels} channels)"
            )
        coefficients = self.scattering.transform_numpy(signals)  # (S, T, N, C)

        if standardize:
            flat = coefficients.reshape(-1, self.n_nodes * self.n_channels)
            self.mean = flat.mean(axis=0)
            self.std = flat.std(axis=0) + 1e-6
            coefficients = (
                (flat - self.mean) / self.std
            ).reshape(coefficients.shape).astype(np.float32)
        else:
            self.mean = None
            self.std = None

        self.coefficients = coefficients.astype(np.float32)

        if compute_tphate:
            if verbose:
                print("Computing T-PHATE distance matrices")
            flat = self.coefficients.reshape(len(signals), signals.shape[1], -1)
            self.distances = tphate_distance_matrices(
                flat, signals=signals, config=tphate_config, verbose=verbose
            )
        else:
            self.distances = None

        self.targets = None if targets is None else np.asarray(targets, dtype=np.float32)
        self.groups = (
            np.arange(len(signals)) if groups is None else np.asarray(groups, dtype=np.int64)
        )

    def __len__(self) -> int:
        return len(self.coefficients)

    def __getitem__(self, index: int) -> RecordingBatch:
        distances = (
            torch.zeros(1)
            if self.distances is None
            else torch.as_tensor(self.distances[index])
        )
        target = (
            torch.zeros(1)
            if self.targets is None
            else torch.as_tensor(np.atleast_1d(self.targets[index]))
        )
        return RecordingBatch(
            coefficients=torch.as_tensor(self.coefficients[index]),
            distances=distances,
            target=target,
            index=index,
        )

    @property
    def input_dim(self) -> int:
        return self.n_nodes * self.n_channels

    @property
    def n_timepoints(self) -> int:
        return self.coefficients.shape[1]

    def subset(self, indices: np.ndarray) -> "ScatteringTrajectoryDataset":
        """Shallow view over a subset of recordings (no recomputation)."""
        indices = np.asarray(indices, dtype=int)
        clone = object.__new__(ScatteringTrajectoryDataset)
        clone.signals = self.signals[indices]
        clone.adjacency = self.adjacency
        clone.scattering = self.scattering
        clone.n_nodes = self.n_nodes
        clone.n_channels = self.n_channels
        clone.mean = self.mean
        clone.std = self.std
        clone.coefficients = self.coefficients[indices]
        clone.distances = None if self.distances is None else self.distances[indices]
        clone.targets = None if self.targets is None else self.targets[indices]
        clone.groups = self.groups[indices]
        return clone

    def save(self, path: Union[str, Path]) -> None:
        payload = {
            "coefficients": self.coefficients,
            "adjacency": self.adjacency,
            "groups": self.groups,
            "signals": self.signals,
        }
        if self.distances is not None:
            payload["distances"] = self.distances
        if self.targets is not None:
            payload["targets"] = self.targets
        np.savez_compressed(path, **payload)


def collate_recordings(batch: List[RecordingBatch]) -> Dict[str, torch.Tensor]:
    """Stack a list of recordings; used as the ``DataLoader`` collate function."""
    return {
        "coefficients": torch.stack([item.coefficients for item in batch]),
        "distances": torch.stack([item.distances for item in batch]),
        "target": torch.stack([item.target for item in batch]),
        "index": torch.as_tensor([item.index for item in batch]),
    }


def grouped_kfold(groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Group-aware k-fold split.

    Every recording sharing a group id lands in the same fold, so no replicate
    of a given coupling value (or scan of a given subject) appears in both the
    training and the validation set.
    """
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    folds = np.array_split(shuffled, n_splits)

    for fold in folds:
        validation = np.flatnonzero(np.isin(groups, fold))
        training = np.flatnonzero(~np.isin(groups, fold))
        yield training, validation


__all__ = [
    "ScatteringTrajectoryDataset",
    "RecordingBatch",
    "collate_recordings",
    "grouped_kfold",
]
