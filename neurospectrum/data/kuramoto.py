"""Kuramoto oscillator simulations on a graph.

The dynamics follow Eq. (1) of the paper::

    d(phi_k)/dt = omega_k + (eta / N) * sum_j A_kj sin(phi_j - phi_k + alpha_k)

with ``omega_k ~ N(1, beta)`` the intrinsic frequency, ``alpha_k`` a phase
frustration term and ``eta`` the coupling strength.  At low ``eta`` oscillators
evolve independently; as ``eta`` grows they lock into a common phase.

Recovering ``eta`` from the observed node time series is the inverse problem
used as the first benchmark for Neurospectrum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from neurospectrum.config import KuramotoConfig
from neurospectrum.data.graphs import hexagonal_lattice

CouplingSchedule = Union[float, Sequence[float], np.ndarray, Callable[[float], float]]


@dataclass
class KuramotoSimulation:
    """A single simulated trial."""

    #: (T, N) observable recorded at each node (the graph signal)
    signal: np.ndarray
    #: (T, N) oscillator phases wrapped to [0, 2 pi)
    phases: np.ndarray
    #: (T,) simulation time
    time: np.ndarray
    #: (T,) coupling strength at each recorded timepoint
    coupling: np.ndarray
    #: (N,) intrinsic frequencies
    omega: np.ndarray
    metadata: Dict[str, float]

    @property
    def order_parameter(self) -> np.ndarray:
        """Kuramoto order parameter ``r(t) = |mean_k exp(i phi_k)|``."""
        return np.abs(np.exp(1j * self.phases).mean(axis=1))


def simulate_kuramoto(
    adjacency: np.ndarray,
    coupling: CouplingSchedule = 0.5,
    n_steps: int = 2000,
    dt: float = 0.1,
    omega_mean: float = 1.0,
    omega_std: float = 0.1,
    phase_shift: float = 0.0,
    noise: float = 0.0,
    subsample: int = 1,
    observable: str = "sin",
    coupling_mode: str = "graph",
    normalization: str = "auto",
    rng: Optional[np.random.Generator] = None,
) -> KuramotoSimulation:
    """Integrate the Kuramoto model with RK4 (Euler-Maruyama if ``noise > 0``).

    Parameters
    ----------
    adjacency:
        (N, N) adjacency matrix of the oscillator network.
    coupling:
        Coupling strength ``eta``.  A scalar keeps it constant; an array of
        length ``n_steps`` (or a callable of time) modulates it over the
        simulation, which is how the transient-synchrony experiment of
        Fig. E.11 is produced.
    observable:
        ``"sin"``, ``"cos"`` or ``"phase"`` -- the scalar recorded per node.
    coupling_mode:
        ``"graph"`` couples neighbours only, ``"global"`` is all-to-all.
    normalization:
        How the coupling sum is normalized.  ``"nodes"`` divides by ``N``, the
        literal form of Eq. (1), which is the mean-field convention and assumes
        every oscillator is coupled to every other.  On a sparse graph -- the
        hexagonal grid has only ~5 neighbours per node -- dividing by ``N``
        makes the effective coupling ``eta * deg / N``, roughly twenty times too
        weak, and the population never synchronizes anywhere in ``eta`` in
        [0, 1].  ``"degree"`` divides by each node's degree instead, so the same
        range of ``eta`` spans the desynchronized-to-entrained transition.
        ``"auto"`` (the default) picks ``"degree"`` for graph coupling and
        ``"nodes"`` for global coupling, which agree with each other on a
        complete graph.
    """
    rng = np.random.default_rng() if rng is None else rng
    adjacency = np.asarray(adjacency, dtype=float)
    n_nodes = adjacency.shape[0]

    if coupling_mode == "global":
        coupling_matrix = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)
    elif coupling_mode == "graph":
        coupling_matrix = adjacency
    else:
        raise ValueError(f"unknown coupling_mode: {coupling_mode!r}")

    if normalization == "auto":
        normalization = "degree" if coupling_mode == "graph" else "nodes"
    if normalization == "nodes":
        divisor = np.full(n_nodes, float(n_nodes))
    elif normalization == "degree":
        divisor = np.maximum(coupling_matrix.sum(axis=1), 1.0)
    else:
        raise ValueError(f"unknown normalization: {normalization!r}")

    eta_t = _coupling_schedule(coupling, n_steps, dt)
    omega = rng.normal(omega_mean, omega_std, size=n_nodes)
    alpha = (
        rng.uniform(-phase_shift, phase_shift, size=n_nodes)
        if phase_shift
        else np.zeros(n_nodes)
    )
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_nodes)

    phases = np.empty((n_steps + 1, n_nodes))
    phases[0] = phi

    def drift(state: np.ndarray, eta: float) -> np.ndarray:
        # sin(phi_j - phi_k + alpha_k) summed over neighbours j of k.
        diff = state[None, :] - state[:, None] + alpha[:, None]
        return omega + (eta / divisor) * (coupling_matrix * np.sin(diff)).sum(axis=1)

    for step in range(n_steps):
        eta = eta_t[step]
        if noise > 0.0:
            phi = phi + dt * drift(phi, eta) + noise * np.sqrt(dt) * rng.normal(
                size=n_nodes
            )
        else:
            k1 = drift(phi, eta)
            k2 = drift(phi + 0.5 * dt * k1, eta)
            k3 = drift(phi + 0.5 * dt * k2, eta)
            k4 = drift(phi + dt * k3, eta)
            phi = phi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        phases[step + 1] = phi

    time = np.arange(n_steps + 1) * dt
    eta_full = np.concatenate([eta_t, eta_t[-1:]])

    keep = slice(None, None, max(1, int(subsample)))
    phases = phases[keep]
    time = time[keep]
    eta_full = eta_full[keep]

    wrapped = np.mod(phases, 2.0 * np.pi)
    if observable == "sin":
        signal = np.sin(phases)
    elif observable == "cos":
        signal = np.cos(phases)
    elif observable == "phase":
        signal = wrapped
    else:
        raise ValueError(f"unknown observable: {observable!r}")

    metadata = {
        "coupling_mean": float(eta_full.mean()),
        "coupling_min": float(eta_full.min()),
        "coupling_max": float(eta_full.max()),
        "n_nodes": int(n_nodes),
        "dt": float(dt),
        "subsample": int(subsample),
    }
    return KuramotoSimulation(
        signal=signal,
        phases=wrapped,
        time=time,
        coupling=eta_full,
        omega=omega,
        metadata=metadata,
    )


def _coupling_schedule(
    coupling: CouplingSchedule, n_steps: int, dt: float
) -> np.ndarray:
    if callable(coupling):
        return np.asarray([float(coupling(step * dt)) for step in range(n_steps)])
    arr = np.atleast_1d(np.asarray(coupling, dtype=float))
    if arr.size == 1:
        return np.full(n_steps, float(arr[0]))
    if arr.size != n_steps:
        raise ValueError(
            f"coupling schedule has length {arr.size}, expected {n_steps}"
        )
    return arr


def transient_coupling_schedule(
    n_steps: int,
    windows: Sequence[Tuple[int, int]] = ((500, 800), (1300, 1600)),
    low: float = 0.0,
    high: float = 1.0,
) -> np.ndarray:
    """Coupling that is switched on during a few windows (Fig. E.11A)."""
    eta = np.full(n_steps, float(low))
    for start, end in windows:
        eta[start:end] = float(high)
    return eta


def generate_coupling_dataset(
    config: Optional[KuramotoConfig] = None,
) -> Dict[str, np.ndarray]:
    """Generate the coupling-strength regression dataset of Sec. 4.2.

    ``len(coupling_values) * replicates_per_value`` independent simulations, each
    with freshly drawn initial phases and natural frequencies.

    Returns a dict with ``signals`` (S, T, N), ``phases`` (S, T, N), ``targets``
    (S,), ``group`` (S,) -- the index of the coupling value, used to keep all
    replicates of one ``eta`` inside the same cross-validation fold -- plus the
    graph and node coordinates.
    """
    config = config or KuramotoConfig()
    adjacency, coordinates = hexagonal_lattice(config.n_rows, config.n_cols)
    rng = np.random.default_rng(config.seed)

    signals: List[np.ndarray] = []
    phases: List[np.ndarray] = []
    targets: List[float] = []
    group: List[int] = []

    for value_idx, eta in enumerate(config.coupling_values):
        for _ in range(config.replicates_per_value):
            sim = simulate_kuramoto(
                adjacency,
                coupling=eta,
                n_steps=config.n_steps,
                dt=config.dt,
                omega_mean=config.omega_mean,
                omega_std=config.omega_std,
                phase_shift=config.phase_shift,
                noise=config.noise,
                subsample=config.subsample,
                observable=config.observable,
                coupling_mode=config.coupling,
                normalization=config.normalization,
                rng=rng,
            )
            signals.append(sim.signal)
            phases.append(sim.phases)
            targets.append(float(eta))
            group.append(value_idx)

    return {
        "signals": np.stack(signals).astype(np.float32),
        "phases": np.stack(phases).astype(np.float32),
        "targets": np.asarray(targets, dtype=np.float32),
        "group": np.asarray(group, dtype=np.int64),
        "adjacency": adjacency.astype(np.float32),
        "coordinates": coordinates.astype(np.float32),
    }


def save_dataset(dataset: Dict[str, np.ndarray], path: str) -> None:
    np.savez_compressed(path, **dataset)


def load_dataset(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


__all__ = [
    "KuramotoSimulation",
    "simulate_kuramoto",
    "transient_coupling_schedule",
    "generate_coupling_dataset",
    "save_dataset",
    "load_dataset",
]
