"""Spatial module: multiscale graph wavelets with learnable attention."""

from neurospectrum.spatial.attention import AttentiveScattering, ScatteringAttention
from neurospectrum.spatial.scattering import (
    GraphScattering,
    diffusion_wavelets,
    flatten_coefficients,
    n_scattering_channels,
    scattering_channel_names,
    unflatten_coefficients,
)

__all__ = [
    "GraphScattering",
    "diffusion_wavelets",
    "scattering_channel_names",
    "n_scattering_channels",
    "flatten_coefficients",
    "unflatten_coefficients",
    "ScatteringAttention",
    "AttentiveScattering",
]
