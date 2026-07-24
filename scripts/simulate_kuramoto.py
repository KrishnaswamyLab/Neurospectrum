#!/usr/bin/env python
"""Generate the Kuramoto coupling-strength dataset (paper Sec. 4.2).

100 oscillators on a hexagonal grid, 2000 steps at dt = 0.1, for 10 coupling
values in [0, 1] with 10 replicates each.

    python scripts/simulate_kuramoto.py --output data/kuramoto/coupling.npz

Add ``--transient`` to additionally simulate the time-varying coupling
experiment of Fig. E.11.
"""

from __future__ import annotations

# Allow running the scripts straight from a checkout, without installing.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import numpy as np

from neurospectrum.config import KuramotoConfig
from neurospectrum.data.graphs import hexagonal_lattice
from neurospectrum.data.kuramoto import (
    generate_coupling_dataset,
    save_dataset,
    simulate_kuramoto,
    transient_coupling_schedule,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/kuramoto/coupling.npz"))
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--n-coupling", type=int, default=10)
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument(
        "--subsample",
        type=int,
        default=5,
        help="keep every k-th timepoint (400 timepoints with the defaults)",
    )
    parser.add_argument("--omega-std", type=float, default=0.1)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--observable", default="sin", choices=["sin", "cos", "phase"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--transient",
        action="store_true",
        help="also simulate the time-varying coupling experiment (Fig. E.11)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = KuramotoConfig(
        n_rows=args.rows,
        n_cols=args.cols,
        coupling_values=tuple(np.linspace(0.0, 1.0, args.n_coupling).round(4)),
        replicates_per_value=args.replicates,
        n_steps=args.steps,
        dt=args.dt,
        omega_std=args.omega_std,
        noise=args.noise,
        subsample=args.subsample,
        observable=args.observable,
        seed=args.seed,
    )

    print(
        f"Simulating {len(config.coupling_values) * config.replicates_per_value} "
        f"trials of {config.n_rows * config.n_cols} oscillators "
        f"({config.n_steps} steps, keeping every {config.subsample})"
    )
    dataset = generate_coupling_dataset(config)
    print(f"  signals {dataset['signals'].shape}  targets {dataset['targets'].shape}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_dataset(dataset, str(args.output))
    print(f"Wrote {args.output}")

    if args.transient:
        adjacency, coordinates = hexagonal_lattice(config.n_rows, config.n_cols)
        schedule = transient_coupling_schedule(config.n_steps)
        simulation = simulate_kuramoto(
            adjacency,
            coupling=schedule,
            n_steps=config.n_steps,
            dt=config.dt,
            omega_std=config.omega_std,
            subsample=config.subsample,
            observable=config.observable,
            rng=np.random.default_rng(config.seed + 1),
        )
        transient_path = args.output.with_name(args.output.stem + "_transient.npz")
        np.savez_compressed(
            transient_path,
            signals=simulation.signal[None].astype(np.float32),
            phases=simulation.phases[None].astype(np.float32),
            coupling=simulation.coupling[None].astype(np.float32),
            order_parameter=simulation.order_parameter[None].astype(np.float32),
            adjacency=adjacency.astype(np.float32),
            coordinates=coordinates.astype(np.float32),
        )
        print(f"Wrote {transient_path}")


if __name__ == "__main__":
    main()
