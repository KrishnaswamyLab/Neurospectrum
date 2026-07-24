"""Temporal module: T-PHATE regularized autoencoder over latent trajectories."""

from neurospectrum.temporal.autoencoder import (
    NeurospectrumEncoder,
    TrajectoryAutoencoder,
)
from neurospectrum.temporal.losses import (
    neurospectrum_loss,
    reconstruction_loss,
    tphate_loss,
)
from neurospectrum.temporal.tphate import (
    TPHATE,
    TPHATEResult,
    tphate_distance_matrices,
)
from neurospectrum.temporal.trainer import (
    build_autoencoder,
    evaluate_autoencoder,
    extract_latent_trajectories,
    load_checkpoint,
    save_checkpoint,
    train_autoencoder,
)

__all__ = [
    "TrajectoryAutoencoder",
    "NeurospectrumEncoder",
    "TPHATE",
    "TPHATEResult",
    "tphate_distance_matrices",
    "reconstruction_loss",
    "tphate_loss",
    "neurospectrum_loss",
    "build_autoencoder",
    "train_autoencoder",
    "evaluate_autoencoder",
    "extract_latent_trajectories",
    "save_checkpoint",
    "load_checkpoint",
]
