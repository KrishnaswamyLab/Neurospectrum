"""Tests for the Kuramoto simulator and the configuration objects."""

import numpy as np
import pytest

from neurospectrum.config import KuramotoConfig, NeurospectrumConfig, TrainingConfig
from neurospectrum.data.graphs import hexagonal_lattice
from neurospectrum.data.kuramoto import (
    generate_coupling_dataset,
    load_dataset,
    save_dataset,
    simulate_kuramoto,
    transient_coupling_schedule,
)


@pytest.fixture(scope="module")
def lattice():
    return hexagonal_lattice(4, 4)[0]


def test_uncoupled_identical_oscillators_keep_their_phase_spread(lattice):
    simulation = simulate_kuramoto(
        lattice, coupling=0.0, n_steps=200, dt=0.1, omega_std=0.0, subsample=2
    )
    order = simulation.order_parameter
    assert np.allclose(order, order[0], atol=1e-8)


def test_strong_coupling_entrains_the_population(lattice):
    simulation = simulate_kuramoto(
        lattice,
        coupling=1.5,
        n_steps=800,
        dt=0.1,
        omega_std=0.1,
        subsample=4,
        rng=np.random.default_rng(0),
    )
    order = simulation.order_parameter
    assert order[-1] > 0.9
    assert order[-1] > order[0]


def test_order_parameter_increases_with_coupling(lattice):
    finals = []
    for coupling in (0.0, 0.5, 1.5):
        simulation = simulate_kuramoto(
            lattice,
            coupling=coupling,
            n_steps=800,
            dt=0.1,
            omega_std=0.2,
            subsample=8,
            rng=np.random.default_rng(1),
        )
        finals.append(simulation.order_parameter[-10:].mean())
    assert finals[0] < finals[-1]


def test_simulation_shapes_and_subsampling(lattice):
    simulation = simulate_kuramoto(lattice, n_steps=100, subsample=5)
    assert simulation.signal.shape == (21, 16)
    assert simulation.phases.shape == (21, 16)
    assert simulation.time.shape == (21,)
    assert simulation.coupling.shape == (21,)
    assert simulation.phases.min() >= 0 and simulation.phases.max() < 2 * np.pi


@pytest.mark.parametrize("observable", ["sin", "cos", "phase"])
def test_observables(lattice, observable):
    simulation = simulate_kuramoto(
        lattice, n_steps=50, subsample=5, observable=observable
    )
    if observable in {"sin", "cos"}:
        assert np.abs(simulation.signal).max() <= 1.0 + 1e-9
    else:
        assert simulation.signal.max() < 2 * np.pi


def test_unknown_observable_raises(lattice):
    with pytest.raises(ValueError, match="observable"):
        simulate_kuramoto(lattice, n_steps=10, observable="tan")


def test_unknown_coupling_mode_raises(lattice):
    with pytest.raises(ValueError, match="coupling_mode"):
        simulate_kuramoto(lattice, n_steps=10, coupling_mode="mean_field")


def test_global_coupling_ignores_the_graph(lattice):
    simulation = simulate_kuramoto(
        lattice,
        coupling=1.5,
        n_steps=600,
        omega_std=0.1,
        coupling_mode="global",
        subsample=6,
        rng=np.random.default_rng(2),
    )
    assert simulation.order_parameter[-1] > 0.9


def test_time_varying_coupling_is_recorded(lattice):
    schedule = transient_coupling_schedule(200, windows=((50, 100), (150, 180)))
    simulation = simulate_kuramoto(lattice, coupling=schedule, n_steps=200, subsample=1)
    assert simulation.coupling[0] == 0.0
    assert simulation.coupling[75] == 1.0
    assert simulation.coupling[120] == 0.0


def test_callable_coupling_schedule(lattice):
    simulation = simulate_kuramoto(
        lattice, coupling=lambda t: 0.5 * t, n_steps=20, dt=0.1, subsample=1
    )
    assert simulation.coupling[-1] > simulation.coupling[0]


def test_mismatched_schedule_length_raises(lattice):
    with pytest.raises(ValueError, match="coupling schedule"):
        simulate_kuramoto(lattice, coupling=np.zeros(7), n_steps=20)


def test_noise_is_reproducible_with_a_seed(lattice):
    kwargs = dict(coupling=0.3, n_steps=50, noise=0.1, subsample=1)
    first = simulate_kuramoto(lattice, rng=np.random.default_rng(7), **kwargs)
    second = simulate_kuramoto(lattice, rng=np.random.default_rng(7), **kwargs)
    assert np.allclose(first.signal, second.signal)


def test_coupling_dataset_layout():
    config = KuramotoConfig(
        n_rows=3,
        n_cols=3,
        coupling_values=(0.0, 0.5),
        replicates_per_value=2,
        n_steps=100,
        subsample=10,
        seed=0,
    )
    dataset = generate_coupling_dataset(config)
    assert dataset["signals"].shape == (4, 11, 9)
    assert dataset["targets"].tolist() == [0.0, 0.0, 0.5, 0.5]
    assert dataset["group"].tolist() == [0, 0, 1, 1]
    assert dataset["adjacency"].shape == (9, 9)
    assert dataset["coordinates"].shape == (9, 2)


def test_dataset_round_trip(tmp_path):
    config = KuramotoConfig(
        n_rows=3, n_cols=3, coupling_values=(0.5,), replicates_per_value=1, n_steps=50
    )
    dataset = generate_coupling_dataset(config)
    path = tmp_path / "kuramoto.npz"
    save_dataset(dataset, str(path))
    reloaded = load_dataset(str(path))
    assert set(reloaded) == set(dataset)
    assert np.allclose(reloaded["signals"], dataset["signals"])


def test_config_round_trip(tmp_path):
    config = NeurospectrumConfig()
    config.training.latent_dim = 11
    config.scattering.n_scales = 6
    path = tmp_path / "config.json"
    config.save(path)

    reloaded = NeurospectrumConfig.load(path)
    assert reloaded.training.latent_dim == 11
    assert reloaded.scattering.n_scales == 6
    assert isinstance(reloaded.training, TrainingConfig)
    assert isinstance(reloaded.kuramoto, KuramotoConfig)


def test_config_ignores_unknown_keys():
    config = NeurospectrumConfig.from_dict(
        {"training": {"latent_dim": 5, "not_a_field": 1}}
    )
    assert config.training.latent_dim == 5
