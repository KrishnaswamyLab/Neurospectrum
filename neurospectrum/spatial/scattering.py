"""Multiscale graph wavelet (scattering) embedding -- paper Sec. 3.1.

Diffusion wavelets are built from powers of the lazy random walk operator
``R = 0.5 (I + A D^-1)``::

    Psi_0 = I - R,    Psi_j = R^{2^{j-1}} - R^{2^j},   1 <= j <= J

Each ``Psi_j`` is a band-pass filter: small ``j`` isolates differences between
neighbouring nodes, large ``j`` captures organization across the whole graph.

Scattering coefficients at timepoint ``t_i`` are then

* zeroth order  ``S0 = X(t_i)``
* first order   ``S1 = |Psi_j X(t_i)|``
* second order  ``S2 = |Psi_j' |Psi_j X(t_i)||``  for ``j < j'``

giving ``1 + (J + 1) + (J + 1) J / 2`` channels per node.  With the default
``J = 4`` that is 16 channels, i.e. ``16 * n_nodes`` features per timepoint.

The transform is implemented in PyTorch so that it composes with the learnable
attention of :mod:`neurospectrum.spatial.attention` and stays differentiable in
the end-to-end model.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from neurospectrum.config import ScatteringConfig
from neurospectrum.data.graphs import lazy_random_walk


def diffusion_wavelets(adjacency: np.ndarray, n_scales: int = 4) -> np.ndarray:
    """Return the filter bank ``[Psi_0, ..., Psi_J]`` as a (J+1, N, N) array."""
    if n_scales < 0:
        raise ValueError("n_scales must be >= 0")
    walk = lazy_random_walk(adjacency)
    identity = np.eye(walk.shape[0])

    powers = {0: identity, 1: walk}
    max_power = 2 ** n_scales
    current = walk.copy()
    exponent = 1
    while exponent < max_power:
        current = current @ current
        exponent *= 2
        powers[exponent] = current

    filters = [identity - walk]
    for j in range(1, n_scales + 1):
        filters.append(powers[2 ** (j - 1)] - powers[2 ** j])
    return np.stack(filters)


def scattering_channel_names(n_scales: int = 4, max_order: int = 2) -> List[str]:
    """Human readable name of every output channel, in output order."""
    names = ["S0"]
    n_filters = n_scales + 1
    if max_order >= 1:
        names += [f"S1|psi{j}" for j in range(n_filters)]
    if max_order >= 2:
        names += [
            f"S2|psi{j}->psi{jp}"
            for j in range(n_filters)
            for jp in range(j + 1, n_filters)
        ]
    return names


def n_scattering_channels(n_scales: int = 4, max_order: int = 2) -> int:
    n_filters = n_scales + 1
    total = 1
    if max_order >= 1:
        total += n_filters
    if max_order >= 2:
        total += n_filters * (n_filters - 1) // 2
    return total


class GraphScattering(nn.Module):
    """Diffusion wavelet scattering transform of a time-varying graph signal.

    Parameters
    ----------
    adjacency:
        (N, N) adjacency matrix of the graph.
    config:
        :class:`~neurospectrum.config.ScatteringConfig`; individual fields can
        also be passed as keyword arguments.

    Shapes
    ------
    input  ``(..., T, N)``   -- scalar signal on every node at every timepoint
    output ``(..., T, N, C)`` -- ``C = n_scattering_channels(...)``
    """

    def __init__(
        self,
        adjacency: np.ndarray,
        config: Optional[ScatteringConfig] = None,
        **overrides,
    ) -> None:
        super().__init__()
        config = config or ScatteringConfig()
        for key, value in overrides.items():
            setattr(config, key, value)
        self.config = config

        filters = diffusion_wavelets(adjacency, config.n_scales)
        self.register_buffer("filters", torch.as_tensor(filters, dtype=torch.float32))

        walk = lazy_random_walk(adjacency)
        lowpass = np.linalg.matrix_power(walk, 2 ** config.n_scales)
        self.register_buffer("lowpass", torch.as_tensor(lowpass, dtype=torch.float32))

        self.n_nodes = int(adjacency.shape[0])
        self.n_channels = n_scattering_channels(config.n_scales, config.max_order)
        self.channel_names = scattering_channel_names(
            config.n_scales, config.max_order
        )

    @property
    def output_dim(self) -> int:
        """Flattened feature dimension per timepoint (``n_nodes * n_channels``)."""
        return self.n_nodes * self.n_channels

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.shape[-1] != self.n_nodes:
            raise ValueError(
                f"signal has {signal.shape[-1]} nodes, graph has {self.n_nodes}"
            )
        filters = self.filters  # (F, N, N)

        channels: List[torch.Tensor] = [signal]

        if self.config.max_order >= 1:
            # (..., T, F, N): apply every band-pass filter to the signal.
            first = torch.einsum("fmn,...tn->...tfm", filters, signal)
            if self.config.modulus:
                first = first.abs()
            channels.extend(first.unbind(dim=-2))

            if self.config.max_order >= 2:
                n_filters = filters.shape[0]
                second = torch.einsum("gmn,...tfn->...tfgm", filters, first)
                if self.config.modulus:
                    second = second.abs()
                for j in range(n_filters):
                    for jp in range(j + 1, n_filters):
                        channels.append(second[..., j, jp, :])

        out = torch.stack(channels, dim=-1)  # (..., T, N, C)

        if self.config.lowpass:
            out = torch.einsum("mn,...tnc->...tmc", self.lowpass, out)
        return out

    @torch.no_grad()
    def transform_numpy(self, signal: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Convenience wrapper for pre-computing coefficients on numpy input.

        ``signal`` is ``(T, N)`` or ``(S, T, N)``; the returned array has a
        trailing channel axis.  Timepoints are processed in chunks to bound the
        memory used by the second-order cascade.
        """
        array = np.asarray(signal, dtype=np.float32)
        squeeze = array.ndim == 2
        if squeeze:
            array = array[None]

        device = self.filters.device
        outputs = []
        for trial in array:
            chunks = []
            for start in range(0, trial.shape[0], batch_size):
                chunk = torch.as_tensor(
                    trial[start : start + batch_size], device=device
                )
                chunks.append(self.forward(chunk).cpu().numpy())
            outputs.append(np.concatenate(chunks, axis=0))
        stacked = np.stack(outputs)
        return stacked[0] if squeeze else stacked


def flatten_coefficients(coefficients: torch.Tensor) -> torch.Tensor:
    """Flatten the trailing ``(N, C)`` axes into a single feature axis."""
    return coefficients.reshape(*coefficients.shape[:-2], -1)


def unflatten_coefficients(
    features: torch.Tensor, n_nodes: int, n_channels: int
) -> torch.Tensor:
    """Inverse of :func:`flatten_coefficients`."""
    return features.reshape(*features.shape[:-1], n_nodes, n_channels)


__all__ = [
    "GraphScattering",
    "diffusion_wavelets",
    "scattering_channel_names",
    "n_scattering_channels",
    "flatten_coefficients",
    "unflatten_coefficients",
]
