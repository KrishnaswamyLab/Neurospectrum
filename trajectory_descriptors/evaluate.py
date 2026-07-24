"""Cross-validated downstream evaluation of trajectory descriptors.

The paper reports 5-fold cross-validation with disjoint groups (all replicates
of one Kuramoto coupling value, or all scans of one subject, stay inside a
single fold).  :func:`cross_validate` follows that protocol and reports MSE for
regression tasks and accuracy for classification.

:func:`ablate_blocks` reruns the same protocol with one descriptor block at a
time, reproducing the per-feature ablation of Table D.4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from trajectory_descriptors.models import DescriptorPredictor
from trajectory_descriptors.pipeline import (
    FEATURE_BLOCKS,
    build_feature_matrix,
    standardize_columns,
)


def grouped_kfold(
    groups: np.ndarray, n_splits: int = 5, seed: int = 0
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Split so that every group lands entirely in one fold."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    for fold in np.array_split(rng.permutation(unique), n_splits):
        validation = np.flatnonzero(np.isin(groups, fold))
        training = np.flatnonzero(~np.isin(groups, fold))
        yield training, validation


@dataclass
class CVResult:
    task: str
    scores: List[float] = field(default_factory=list)
    predictions: List[np.ndarray] = field(default_factory=list)
    targets: List[np.ndarray] = field(default_factory=list)

    @property
    def metric(self) -> str:
        return "mse" if self.task == "regression" else "accuracy"

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores)) if self.scores else float("nan")

    @property
    def std(self) -> float:
        return float(np.std(self.scores)) if self.scores else float("nan")

    def __str__(self) -> str:
        return f"{self.metric} = {self.mean:.4f} +/- {self.std:.4f}"


def _score(
    prediction: np.ndarray, target: np.ndarray, task: str
) -> float:
    if task == "regression":
        return float(np.mean((prediction.ravel() - target.ravel()) ** 2))
    return float(np.mean(prediction.argmax(axis=-1) == target.ravel().astype(int)))


def _train_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    task: str,
    output_dim: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    hidden_dims: Sequence[int],
    dropout: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    model = DescriptorPredictor(
        input_dim=x_train.shape[1],
        output_dim=output_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
        task=task,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    x_train_t = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    y_train_t = torch.as_tensor(y_train, device=device)
    x_valid_t = torch.as_tensor(x_valid, dtype=torch.float32, device=device)

    n_samples = len(x_train_t)
    generator = np.random.default_rng(seed)
    # BatchNorm needs at least two samples per step.
    batch_size = max(2, min(batch_size, n_samples))

    for _ in range(epochs):
        model.train()
        order = generator.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            index = order[start : start + batch_size]
            if len(index) < 2:
                continue
            batch_index = torch.as_tensor(index, device=device)
            prediction = model(x_train_t[batch_index])
            loss = model.loss(prediction, y_train_t[batch_index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        prediction = model(x_valid_t).cpu().numpy()
    return prediction, _score(prediction, y_valid, task)


def cross_validate(
    features: np.ndarray,
    targets: np.ndarray,
    groups: Optional[np.ndarray] = None,
    task: str = "regression",
    n_splits: int = 5,
    epochs: int = 300,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden_dims: Sequence[int] = (256, 128),
    dropout: float = 0.3,
    batch_size: int = 16,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = True,
) -> CVResult:
    """Group-aware k-fold evaluation of a descriptor feature matrix."""
    features = np.asarray(features, dtype=np.float32)
    targets = np.asarray(targets)
    groups = np.arange(len(features)) if groups is None else np.asarray(groups)

    output_dim = 1 if task == "regression" else int(targets.max()) + 1
    torch_device = torch.device(device)
    result = CVResult(task=task)

    for fold, (train_index, valid_index) in enumerate(
        grouped_kfold(groups, n_splits=n_splits, seed=seed)
    ):
        if len(train_index) == 0 or len(valid_index) == 0:
            continue
        # Standardize using training statistics only, to avoid leakage.
        x_train, x_valid = standardize_columns(
            features[train_index], features[valid_index]
        )

        y_train = targets[train_index].astype(
            np.float32 if task == "regression" else np.int64
        )
        y_valid = targets[valid_index]

        prediction, score = _train_fold(
            x_train,
            y_train,
            x_valid,
            y_valid,
            task=task,
            output_dim=output_dim,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            hidden_dims=hidden_dims,
            dropout=dropout,
            batch_size=batch_size,
            seed=seed + fold,
            device=torch_device,
        )
        result.scores.append(score)
        result.predictions.append(prediction)
        result.targets.append(np.asarray(y_valid))
        if verbose:
            print(f"  fold {fold + 1}/{n_splits}: {result.metric} = {score:.4f}")

    return result


def ablate_blocks(
    descriptors: Dict[str, np.ndarray],
    targets: np.ndarray,
    groups: Optional[np.ndarray] = None,
    blocks: Sequence[str] = FEATURE_BLOCKS,
    task: str = "regression",
    verbose: bool = True,
    **kwargs,
) -> Dict[str, CVResult]:
    """Evaluate each descriptor block on its own, then all of them together."""
    available = [block for block in blocks if block in descriptors]
    results: Dict[str, CVResult] = {}

    for block in available:
        if verbose:
            print(f"\n[{block}]")
        matrix, _ = build_feature_matrix(descriptors, blocks=[block])
        results[block] = cross_validate(
            matrix, targets, groups=groups, task=task, verbose=verbose, **kwargs
        )

    if len(available) > 1:
        if verbose:
            print("\n[all]")
        matrix, _ = build_feature_matrix(descriptors, blocks=available)
        results["all"] = cross_validate(
            matrix, targets, groups=groups, task=task, verbose=verbose, **kwargs
        )
    return results


def summarize(results: Dict[str, CVResult]) -> str:
    """Format ablation results as a table."""
    lines = [f"{'features':<16}{'metric':<12}{'mean':>10}{'std':>10}"]
    lines.append("-" * 48)
    for name, result in results.items():
        lines.append(
            f"{name:<16}{result.metric:<12}{result.mean:>10.4f}{result.std:>10.4f}"
        )
    return "\n".join(lines)


__all__ = ["cross_validate", "ablate_blocks", "grouped_kfold", "summarize", "CVResult"]
