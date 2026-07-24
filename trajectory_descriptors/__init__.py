"""Geometric and topological descriptors of latent trajectories.

A standalone companion to :mod:`neurospectrum`.  It takes latent trajectories
``z(t_1), ..., z(t_n)`` -- from the Neurospectrum autoencoder or from any other
source -- and summarizes each one with a principled set of descriptors:

* **curvature** -- local circle fitting over short temporal windows, i.e. how
  rapidly the neural state reconfigures;
* **path signatures** -- iterated integrals encoding ordered, multiscale
  interactions between latent dimensions;
* **Betti curves** -- persistent homology of a Vietoris-Rips filtration,
  counting connected components and loops across scales;
* **recurrent embeddings** -- the final hidden state of an RNN over the
  trajectory, capturing longer-range dependencies.

The descriptors are concatenated and passed to a feed-forward predictor.  They
can be used post hoc on frozen trajectories
(:class:`~trajectory_descriptors.models.DescriptorPredictor`) or, for the
differentiable ones, computed inside the network so that encoder and predictor
train jointly (:class:`~trajectory_descriptors.models.EndToEndPredictor`).

The package depends only on numpy, torch and -- for homology beyond ``H_0`` --
``ripser``; it does not import :mod:`neurospectrum`.
"""

from trajectory_descriptors.curvature import (
    DifferentiableCurvature,
    circle_fit_curvature,
    curvature_summary,
)
from trajectory_descriptors.evaluate import (
    CVResult,
    ablate_blocks,
    cross_validate,
    summarize,
)
from trajectory_descriptors.models import (
    DescriptorPredictor,
    EndToEndPredictor,
    LatentEncoderWrapper,
)
from trajectory_descriptors.path_signature import (
    PathSignature,
    path_signature,
    path_signature_numpy,
    signature_dim,
)
from trajectory_descriptors.persistence import (
    betti_curve,
    betti_curves,
    diagram_summary,
    persistence_diagrams,
    topological_features,
)
from trajectory_descriptors.pipeline import (
    DescriptorSettings,
    build_feature_matrix,
    descriptor_dims,
    extract_descriptors,
)
from trajectory_descriptors.rnn import RNNSummary

__all__ = [
    "circle_fit_curvature",
    "curvature_summary",
    "DifferentiableCurvature",
    "path_signature",
    "path_signature_numpy",
    "signature_dim",
    "PathSignature",
    "persistence_diagrams",
    "betti_curve",
    "betti_curves",
    "diagram_summary",
    "topological_features",
    "RNNSummary",
    "DescriptorSettings",
    "extract_descriptors",
    "build_feature_matrix",
    "descriptor_dims",
    "DescriptorPredictor",
    "EndToEndPredictor",
    "LatentEncoderWrapper",
    "cross_validate",
    "ablate_blocks",
    "summarize",
    "CVResult",
]

__version__ = "0.1.0"
