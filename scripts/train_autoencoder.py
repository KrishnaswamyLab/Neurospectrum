#!/usr/bin/env python
"""Stage 1: learn latent trajectories with T-PHATE regularization.

Computes scattering coefficients with learnable attention over nodes and scales,
pre-computes the T-PHATE diffusion distances of every recording, and trains the
autoencoder to reconstruct the coefficients while matching those distances in
latent space.

    python scripts/train_autoencoder.py \
        --dataset data/kuramoto/coupling.npz \
        --output results/kuramoto
"""

from __future__ import annotations

# Allow running the scripts straight from a checkout, without installing.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np

from neurospectrum.config import NeurospectrumConfig
from neurospectrum.data.datasets import ScatteringTrajectoryDataset
from neurospectrum.data.kuramoto import load_dataset
from neurospectrum.temporal.trainer import (
    build_autoencoder,
    extract_latent_trajectories,
    save_checkpoint,
    train_autoencoder,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/kuramoto"))
    parser.add_argument("--config", type=Path, default=None, help="JSON config to load")
    # These default to None so that an explicit flag overrides --config, while an
    # omitted flag leaves the config (or the dataclass default) untouched.
    parser.add_argument("--latent-dim", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--timepoints-per-batch", type=int)
    parser.add_argument("--lambda-tphate", type=float)
    parser.add_argument("--lambda-attention", type=float)
    parser.add_argument("--n-scales", type=int)
    parser.add_argument("--attention", choices=["node", "channel", "node_channel"])
    parser.add_argument(
        "--no-tphate",
        action="store_true",
        help="ablation: train a plain autoencoder without temporal regularization",
    )
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = (
        NeurospectrumConfig.load(args.config) if args.config else NeurospectrumConfig()
    )

    def override(section, field: str, value) -> None:
        if value is not None:
            setattr(section, field, value)

    override(config.scattering, "n_scales", args.n_scales)
    override(config.scattering, "attention", args.attention)
    override(config.training, "latent_dim", args.latent_dim)
    override(config.training, "epochs", args.epochs)
    override(config.training, "lr", args.lr)
    override(config.training, "batch_size", args.batch_size)
    override(config.training, "timepoints_per_batch", args.timepoints_per_batch)
    override(config.training, "lambda_tphate", args.lambda_tphate)
    override(config.training, "lambda_attention", args.lambda_attention)
    override(config.training, "device", args.device)
    override(config.training, "seed", args.seed)
    if args.no_tphate:
        config.training.lambda_tphate = 0.0

    raw = load_dataset(str(args.dataset))
    signals = raw["signals"]
    adjacency = raw["adjacency"]
    targets = raw.get("targets")
    groups = raw.get("group")
    print(f"Loaded {signals.shape[0]} recordings of shape {signals.shape[1:]}")

    dataset = ScatteringTrajectoryDataset(
        signals=signals,
        adjacency=adjacency,
        targets=targets,
        groups=groups,
        scattering_config=config.scattering,
        tphate_config=config.tphate,
        compute_tphate=not args.no_tphate,
        verbose=True,
    )
    print(
        f"Scattering features: {dataset.n_nodes} nodes x {dataset.n_channels} channels "
        f"= {dataset.input_dim} per timepoint"
    )

    model = build_autoencoder(
        dataset, config.training, attention_mode=config.scattering.attention
    )
    model, history = train_autoencoder(dataset, model=model, config=config.training)

    args.output.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        args.output / "autoencoder.pt", model, config.training, history=history
    )
    config.save(args.output / "config.json")

    trajectories = extract_latent_trajectories(model, dataset)
    payload = {"trajectories": trajectories, "groups": dataset.groups}
    if dataset.targets is not None:
        payload["targets"] = dataset.targets
    np.savez_compressed(args.output / "latent_trajectories.npz", **payload)

    importance = model.attention_importance()
    if importance is not None:
        np.savez_compressed(args.output / "attention.npz", **importance)
        ranked = np.argsort(importance["node"])[::-1][:10]
        print("Top attended nodes:", ranked.tolist())

    (args.output / "history.json").write_text(json.dumps(history.as_dict(), indent=2))
    print(f"Latent trajectories {trajectories.shape} -> {args.output}")


if __name__ == "__main__":
    main()
