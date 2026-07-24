#!/usr/bin/env python
"""Stage 2: geometric and topological descriptors of the latent trajectories.

    python scripts/extract_descriptors.py \
        --trajectories results/kuramoto/latent_trajectories.npz \
        --output results/kuramoto/descriptors.npz

Computes curvature, path signatures, Betti curves and -- with ``--rnn`` -- an
untrained recurrent embedding of each trajectory.  The recurrent summary is
normally learned jointly with the predictor instead; see
``trajectory_descriptors.models.EndToEndPredictor`` for that route.
"""

from __future__ import annotations

# Allow running the scripts straight from a checkout, without installing.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import numpy as np

from trajectory_descriptors.pipeline import (
    DescriptorSettings,
    build_feature_matrix,
    extract_descriptors,
)
from trajectory_descriptors.rnn import RNNSummary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/descriptors.npz"))
    parser.add_argument("--signature-depth", type=int, default=3)
    parser.add_argument(
        "--signature-dim",
        type=int,
        default=3,
        help="PCA dimension used for curvature and path signatures (0 = keep all)",
    )
    parser.add_argument("--betti-max-dim", type=int, default=1)
    parser.add_argument("--betti-resolution", type=int, default=64)
    parser.add_argument("--betti-max-points", type=int, default=500)
    parser.add_argument("--curvature-window", type=float, default=0.05)
    parser.add_argument("--no-curvature", action="store_true")
    parser.add_argument("--no-signature", action="store_true")
    parser.add_argument("--no-betti", action="store_true")
    parser.add_argument(
        "--rnn", action="store_true", help="add an untrained RNN embedding"
    )
    parser.add_argument("--rnn-hidden", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.trajectories) as handle:
        trajectories = handle["trajectories"]
        targets = handle["targets"] if "targets" in handle.files else None
        groups = handle["groups"] if "groups" in handle.files else None
    print(f"Loaded trajectories {trajectories.shape}")

    settings = DescriptorSettings(
        use_curvature=not args.no_curvature,
        use_path_signature=not args.no_signature,
        use_betti=not args.no_betti,
        curvature_window_frac=args.curvature_window,
        signature_depth=args.signature_depth,
        signature_dim=args.signature_dim or None,
        betti_max_dim=args.betti_max_dim,
        betti_resolution=args.betti_resolution,
        betti_max_points=args.betti_max_points,
    )

    rnn_embeddings = None
    if args.rnn:
        import torch

        torch.manual_seed(args.seed)
        rnn = RNNSummary(trajectories.shape[-1], hidden_dim=args.rnn_hidden)
        rnn_embeddings = rnn.embed(trajectories)

    descriptors = extract_descriptors(
        trajectories, settings=settings, rnn_embeddings=rnn_embeddings, verbose=True
    )
    for name, values in descriptors.items():
        print(f"  {name:<20} {values.shape}")

    matrix, names = build_feature_matrix(descriptors)
    print(f"Feature matrix {matrix.shape}")

    payload = dict(descriptors)
    payload["feature_matrix"] = matrix
    payload["feature_names"] = np.asarray(names)
    if targets is not None:
        payload["targets"] = targets
    if groups is not None:
        payload["groups"] = groups

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
