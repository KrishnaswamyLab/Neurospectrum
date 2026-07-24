#!/usr/bin/env python
"""Stage 3: downstream prediction from trajectory descriptors.

Regress the Kuramoto coupling strength (or classify a label) from the
descriptors, with 5-fold group-aware cross-validation, and report the
per-descriptor ablation of Table D.4.

    python scripts/run_downstream.py --descriptors results/kuramoto/descriptors.npz
"""

from __future__ import annotations

# Allow running the scripts straight from a checkout, without installing.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np

from trajectory_descriptors.evaluate import ablate_blocks, cross_validate, summarize
from trajectory_descriptors.pipeline import FEATURE_BLOCKS, build_feature_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--task", default="regression", choices=["regression", "classification"]
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="also evaluate every descriptor block on its own",
    )
    parser.add_argument(
        "--blocks",
        nargs="*",
        default=None,
        help=f"descriptor blocks to use (default: all of {list(FEATURE_BLOCKS)})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.descriptors, allow_pickle=False) as handle:
        available = set(handle.files)
        descriptors = {
            name: handle[name] for name in FEATURE_BLOCKS if name in available
        }
        if "targets" not in available:
            raise SystemExit("descriptor file has no `targets`; nothing to predict")
        targets = handle["targets"]
        groups = handle["groups"] if "groups" in available else None

    blocks = args.blocks or [name for name in FEATURE_BLOCKS if name in descriptors]
    matrix, _ = build_feature_matrix(descriptors, blocks=blocks)
    print(f"Features {matrix.shape} | targets {targets.shape} | blocks {blocks}")

    shared = dict(
        task=args.task,
        n_splits=args.n_splits,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        dropout=args.dropout,
        seed=args.seed,
        device=args.device,
    )

    print("\n[all requested blocks]")
    result = cross_validate(matrix, targets, groups=groups, **shared)
    print(f"\nNeurospectrum ({'+'.join(blocks)}): {result}")

    summary = {"all": {"mean": result.mean, "std": result.std, "scores": result.scores}}

    if args.ablate:
        results = ablate_blocks(descriptors, targets, groups=groups, **shared)
        print("\n" + summarize(results))
        summary = {
            name: {"mean": value.mean, "std": value.std, "scores": value.scores}
            for name, value in results.items()
        }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2))
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
