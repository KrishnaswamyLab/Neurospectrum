"""Configuration dataclasses for the Neurospectrum pipeline.

Every stage of the pipeline (simulation, spatial embedding, temporal
regularization, training, trajectory descriptors) is driven by a dataclass so
that experiments can be serialized to / restored from JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


@dataclass
class KuramotoConfig:
    """Parameters of the Kuramoto oscillator benchmark (paper Sec. 4.2)."""

    n_rows: int = 10
    n_cols: int = 10
    #: coupling strengths sampled for the regression dataset
    coupling_values: Tuple[float, ...] = tuple(round(0.1 * i, 2) for i in range(10))
    replicates_per_value: int = 10
    n_steps: int = 2000
    dt: float = 0.1
    #: intrinsic frequencies are drawn from N(omega_mean, omega_std)
    omega_mean: float = 1.0
    omega_std: float = 0.1
    #: phase frustration alpha_k ~ U(-phase_shift, phase_shift)
    phase_shift: float = 0.0
    #: additive phase noise (std of the Wiener increment)
    noise: float = 0.0
    #: keep every ``subsample`` timepoint of the simulation
    subsample: int = 5
    #: observable recorded at each node: "sin", "cos" or "phase"
    observable: str = "sin"
    #: couple through graph neighbours ("graph") or all-to-all ("global")
    coupling: str = "graph"
    #: normalize the coupling sum by node degree, by N, or "auto" (see
    #: :func:`neurospectrum.data.kuramoto.simulate_kuramoto`)
    normalization: str = "auto"
    seed: int = 0


@dataclass
class ScatteringConfig:
    """Diffusion wavelet scattering transform (paper Sec. 3.1)."""

    #: number of dyadic wavelet scales; the filter bank has ``n_scales + 1``
    #: filters (Psi_0 = I - R and Psi_j = R^{2^{j-1}} - R^{2^j}, 1 <= j <= J)
    n_scales: int = 4
    #: highest scattering order to compute (0, 1 or 2)
    max_order: int = 2
    #: apply |.| to first order coefficients before the second order cascade
    modulus: bool = True
    #: optionally low-pass every channel with R^{2^J} before output
    lowpass: bool = False
    #: attention granularity: "node", "channel" or "node_channel"
    attention: str = "node_channel"


@dataclass
class TPHATEConfig:
    """Dual-view (data + time) diffusion operator used as a regularizer."""

    knn: int = 5
    decay: int = 40
    #: anisotropy parameter alpha of the density-normalized kernel
    anisotropy: float = 1.0
    #: diffusion time; ``None`` selects it from the von Neumann entropy knee
    t_diffusion: Optional[int] = None
    t_max: int = 100
    #: maximum autocorrelation lag; ``None`` uses the first zero crossing
    max_lag: Optional[int] = None
    #: scale the target distance matrix to unit mean before regularizing
    normalize_distances: bool = True
    #: number of components of the (visualization only) MDS embedding
    n_components: int = 3


@dataclass
class TrainingConfig:
    """Stage 1: training the T-PHATE regularized autoencoder."""

    latent_dim: int = 8
    hidden_dims: Tuple[int, ...] = (512, 256)
    dropout: float = 0.1
    epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 4
    #: number of timepoints sampled per sequence for the T-PHATE loss
    timepoints_per_batch: int = 128
    #: weight of the T-PHATE distance matching loss
    lambda_tphate: float = 1.0
    #: L1 penalty on the attention weights (encourages sparse node/scale usage)
    lambda_attention: float = 0.0
    seed: int = 0
    device: str = "auto"


@dataclass
class DescriptorConfig:
    """Stage 2: geometric / topological summaries of the latent trajectory."""

    use_curvature: bool = True
    use_path_signature: bool = True
    use_betti: bool = True
    use_rnn: bool = True
    #: circle-fit neighbourhood as a fraction of the trajectory length
    curvature_window_frac: float = 0.05
    #: number of quantiles used to summarize the curvature profile
    curvature_summary_bins: int = 16
    signature_depth: int = 3
    #: PCA dimension the trajectory is reduced to before signatures / homology
    signature_dim: Optional[int] = 3
    betti_max_dim: int = 1
    betti_resolution: int = 64
    rnn_hidden_dim: int = 64


@dataclass
class NeurospectrumConfig:
    """Top level configuration bundling every stage."""

    kuramoto: KuramotoConfig = field(default_factory=KuramotoConfig)
    scattering: ScatteringConfig = field(default_factory=ScatteringConfig)
    tphate: TPHATEConfig = field(default_factory=TPHATEConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    descriptors: DescriptorConfig = field(default_factory=DescriptorConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NeurospectrumConfig":
        kwargs = {}
        for f in fields(cls):
            sub = data.get(f.name)
            if sub is None:
                continue
            kwargs[f.name] = _build(f.type, sub)
        return cls(**kwargs)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "NeurospectrumConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))


_SECTIONS = {
    "KuramotoConfig": KuramotoConfig,
    "ScatteringConfig": ScatteringConfig,
    "TPHATEConfig": TPHATEConfig,
    "TrainingConfig": TrainingConfig,
    "DescriptorConfig": DescriptorConfig,
}


def _build(type_hint: Any, data: Dict[str, Any]) -> Any:
    """Instantiate a section dataclass from a plain dict.

    ``from __future__ import annotations`` turns the field types into strings,
    so the section is looked up by name.
    """
    if is_dataclass(type_hint):
        cls = type_hint
    else:
        cls = _SECTIONS[str(type_hint)]
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


def default_config() -> NeurospectrumConfig:
    return NeurospectrumConfig()


__all__: List[str] = [
    "KuramotoConfig",
    "ScatteringConfig",
    "TPHATEConfig",
    "TrainingConfig",
    "DescriptorConfig",
    "NeurospectrumConfig",
    "default_config",
]
