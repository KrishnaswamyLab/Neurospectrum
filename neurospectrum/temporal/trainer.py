"""Stage 1 training loop: latent trajectories with T-PHATE regularization.

The autoencoder is trained on whole recordings.  For each recording in a batch
we sample a contiguous block of timepoints, encode them, and match their pairwise
latent distances to the corresponding block of the pre-computed T-PHATE distance
matrix.  Sampling contiguous blocks (rather than scattered timepoints) keeps the
temporal view of the regularizer meaningful and bounds the cost of the quadratic
term at ``O(timepoints_per_batch^2)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from neurospectrum.config import TrainingConfig
from neurospectrum.spatial.attention import ScatteringAttention
from neurospectrum.temporal.autoencoder import TrajectoryAutoencoder
from neurospectrum.temporal.losses import neurospectrum_loss

if TYPE_CHECKING:  # avoids a cycle: datasets -> tphate -> temporal -> trainer
    from neurospectrum.data.datasets import ScatteringTrajectoryDataset


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrainingHistory:
    total: List[float] = field(default_factory=list)
    recon: List[float] = field(default_factory=list)
    tphate: List[float] = field(default_factory=list)
    validation: List[float] = field(default_factory=list)

    def as_dict(self) -> Dict[str, List[float]]:
        return {
            "total": self.total,
            "recon": self.recon,
            "tphate": self.tphate,
            "validation": self.validation,
        }


def build_autoencoder(
    dataset: "ScatteringTrajectoryDataset",
    config: Optional[TrainingConfig] = None,
    attention_mode: str = "node_channel",
) -> TrajectoryAutoencoder:
    """Instantiate the autoencoder (with attention) matching a dataset."""
    config = config or TrainingConfig()
    attention = ScatteringAttention(
        dataset.n_nodes, dataset.n_channels, mode=attention_mode
    )
    return TrajectoryAutoencoder(
        input_dim=dataset.input_dim,
        latent_dim=config.latent_dim,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
        attention=attention,
    )


def _sample_block(n_timepoints: int, block: int, rng: np.random.Generator) -> np.ndarray:
    if block >= n_timepoints:
        return np.arange(n_timepoints)
    start = int(rng.integers(0, n_timepoints - block + 1))
    return np.arange(start, start + block)


def train_autoencoder(
    dataset: "ScatteringTrajectoryDataset",
    model: Optional[TrajectoryAutoencoder] = None,
    config: Optional[TrainingConfig] = None,
    validation: Optional["ScatteringTrajectoryDataset"] = None,
    verbose: bool = True,
) -> tuple:
    """Train the T-PHATE regularized autoencoder.

    Returns ``(model, history)``.
    """
    from neurospectrum.data.datasets import collate_recordings

    config = config or TrainingConfig()
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    device = resolve_device(config.device)
    model = model if model is not None else build_autoencoder(dataset, config)
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_recordings,
    )
    history = TrainingHistory()

    for epoch in range(config.epochs):
        model.train()
        epoch_terms = {"total": 0.0, "recon": 0.0, "tphate": 0.0}
        n_batches = 0

        for batch in loader:
            coefficients = batch["coefficients"].to(device)  # (B, T, N, C)
            distances = batch["distances"].to(device)  # (B, T, T)

            n_timepoints = coefficients.shape[1]
            index = torch.as_tensor(
                _sample_block(n_timepoints, config.timepoints_per_batch, rng),
                device=device,
            )
            coefficients = coefficients[:, index]
            has_distances = distances.dim() == 3 and distances.shape[-1] == n_timepoints
            block_distances = (
                distances[:, index][:, :, index] if has_distances else None
            )

            output = model(coefficients)
            penalty = (
                model.attention.penalty() if model.attention is not None else None
            )
            terms = neurospectrum_loss(
                reconstruction=output["reconstruction"],
                target=output["target"],
                latent=output["latent"],
                target_distances=block_distances,
                lambda_tphate=config.lambda_tphate,
                attention_penalty=penalty,
                lambda_attention=config.lambda_attention,
            )

            optimizer.zero_grad()
            terms["total"].backward()
            optimizer.step()

            epoch_terms["total"] += float(terms["total"])
            epoch_terms["recon"] += float(terms["recon"])
            epoch_terms["tphate"] += float(terms.get("tphate", 0.0))
            n_batches += 1

        for key in epoch_terms:
            epoch_terms[key] /= max(n_batches, 1)
        history.total.append(epoch_terms["total"])
        history.recon.append(epoch_terms["recon"])
        history.tphate.append(epoch_terms["tphate"])

        if validation is not None:
            history.validation.append(evaluate_autoencoder(model, validation, config))

        if verbose and ((epoch + 1) % max(1, config.epochs // 10) == 0 or epoch == 0):
            message = (
                f"epoch {epoch + 1:4d}/{config.epochs}  "
                f"total={epoch_terms['total']:.4f}  "
                f"recon={epoch_terms['recon']:.4f}  "
                f"tphate={epoch_terms['tphate']:.4f}"
            )
            if validation is not None:
                message += f"  val={history.validation[-1]:.4f}"
            print(message)

    return model, history


@torch.no_grad()
def evaluate_autoencoder(
    model: TrajectoryAutoencoder,
    dataset: "ScatteringTrajectoryDataset",
    config: Optional[TrainingConfig] = None,
) -> float:
    """Mean total loss over a dataset, using the full time axis per recording."""
    config = config or TrainingConfig()
    device = next(model.parameters()).device
    model.eval()

    totals = []
    for item in dataset:
        coefficients = item.coefficients.to(device)
        output = model(coefficients)
        distances = item.distances.to(device)
        has_distances = distances.dim() == 2 and distances.shape[0] == coefficients.shape[0]
        terms = neurospectrum_loss(
            reconstruction=output["reconstruction"],
            target=output["target"],
            latent=output["latent"],
            target_distances=distances if has_distances else None,
            lambda_tphate=config.lambda_tphate,
        )
        totals.append(float(terms["total"]))
    return float(np.mean(totals)) if totals else float("nan")


@torch.no_grad()
def extract_latent_trajectories(
    model: TrajectoryAutoencoder,
    dataset: "ScatteringTrajectoryDataset",
    batch_size: int = 512,
) -> np.ndarray:
    """Encode every recording into its latent trajectory ``(S, T, d)``."""
    device = next(model.parameters()).device
    model.eval()
    trajectories = [
        model.latent_trajectory(item.coefficients.to(device), batch_size=batch_size)
        .cpu()
        .numpy()
        for item in dataset
    ]
    return np.stack(trajectories).astype(np.float32)


def save_checkpoint(
    path: Union[str, Path],
    model: TrajectoryAutoencoder,
    config: TrainingConfig,
    history: Optional[TrainingHistory] = None,
    extra: Optional[Dict] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "input_dim": model.input_dim,
        "latent_dim": model.latent_dim,
        "config": config.__dict__,
        "history": history.as_dict() if history is not None else None,
    }
    if model.attention is not None:
        payload["attention"] = {
            "n_nodes": model.attention.n_nodes,
            "n_channels": model.attention.n_channels,
            "mode": model.attention.mode,
        }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: Union[str, Path], map_location: str = "cpu") -> TrajectoryAutoencoder:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    attention = None
    if "attention" in payload:
        attention = ScatteringAttention(**payload["attention"])
    config = TrainingConfig(**payload["config"])
    model = TrajectoryAutoencoder(
        input_dim=payload["input_dim"],
        latent_dim=payload["latent_dim"],
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
        attention=attention,
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


__all__ = [
    "build_autoencoder",
    "train_autoencoder",
    "evaluate_autoencoder",
    "extract_latent_trajectories",
    "save_checkpoint",
    "load_checkpoint",
    "resolve_device",
    "TrainingHistory",
]
