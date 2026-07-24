"""Neurospectrum: geometric and topological deep learning for neural activity.

The package is organized around the two modules described in the paper:

``neurospectrum.spatial``
    Multiscale graph wavelet (scattering) embedding of the brain signal at each
    timepoint, modulated by learnable attention over nodes and scales.

``neurospectrum.temporal``
    A T-PHATE regularized autoencoder that compresses the sequence of spatial
    embeddings into a low dimensional latent trajectory.

Geometric and topological summaries of the learned latent trajectories live in
the sibling package :mod:`trajectory_descriptors`.
"""

from neurospectrum.config import (
    DescriptorConfig,
    KuramotoConfig,
    NeurospectrumConfig,
    ScatteringConfig,
    TPHATEConfig,
    TrainingConfig,
)

__all__ = [
    "NeurospectrumConfig",
    "KuramotoConfig",
    "ScatteringConfig",
    "TPHATEConfig",
    "TrainingConfig",
    "DescriptorConfig",
]

__version__ = "0.1.0"
