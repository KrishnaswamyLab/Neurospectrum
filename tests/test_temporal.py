"""Tests for the temporal module: T-PHATE geometry, autoencoder, training."""

import numpy as np
import pytest
import torch

from neurospectrum.config import (
    KuramotoConfig,
    ScatteringConfig,
    TPHATEConfig,
    TrainingConfig,
)
from neurospectrum.data.datasets import ScatteringTrajectoryDataset, grouped_kfold
from neurospectrum.data.kuramoto import generate_coupling_dataset
from neurospectrum.spatial.attention import ScatteringAttention
from neurospectrum.temporal.autoencoder import TrajectoryAutoencoder
from neurospectrum.temporal.losses import latent_distances, tphate_loss
from neurospectrum.temporal.tphate import (
    TPHATE,
    autocorrelation_function,
    find_knee_point,
    potential_distances,
    row_normalize,
    temporal_diffusion_operator,
)
from neurospectrum.temporal.trainer import (
    build_autoencoder,
    extract_latent_trajectories,
    load_checkpoint,
    save_checkpoint,
    train_autoencoder,
)


@pytest.fixture(scope="module")
def kuramoto():
    return generate_coupling_dataset(
        KuramotoConfig(
            n_rows=4,
            n_cols=4,
            coupling_values=(0.0, 0.5, 1.0),
            replicates_per_value=2,
            n_steps=300,
            subsample=5,
            seed=1,
        )
    )


@pytest.fixture(scope="module")
def dataset(kuramoto):
    return ScatteringTrajectoryDataset(
        signals=kuramoto["signals"],
        adjacency=kuramoto["adjacency"],
        targets=kuramoto["targets"],
        groups=kuramoto["group"],
        scattering_config=ScatteringConfig(n_scales=3),
        tphate_config=TPHATEConfig(knn=3, t_max=30),
    )


def test_autocorrelation_starts_at_one():
    rng = np.random.default_rng(0)
    signal = np.cumsum(rng.normal(size=(80, 5)), axis=0)
    acf = autocorrelation_function(signal)
    assert acf[0] == pytest.approx(1.0)
    assert len(acf) == 80


def test_autocorrelation_of_constant_signal_is_zero():
    assert np.allclose(autocorrelation_function(np.ones((20, 3))), 0.0)


def test_temporal_operator_is_row_stochastic_and_banded():
    time = np.linspace(0, 6 * np.pi, 120)
    signal = np.stack([np.sin(time), np.cos(time)], axis=1)
    operator, dropoff = temporal_diffusion_operator(signal)
    assert np.allclose(operator.sum(axis=1), 1.0)
    assert 2 <= dropoff <= 120
    # No affinity beyond the dropoff lag.
    lags = np.abs(np.subtract.outer(np.arange(120), np.arange(120)))
    assert np.allclose(operator[lags >= dropoff], 0.0)


def test_row_normalize_handles_empty_rows():
    matrix = np.array([[0.0, 0.0], [1.0, 3.0]])
    normalized = row_normalize(matrix)
    assert np.allclose(normalized.sum(axis=1), 1.0)


def test_find_knee_point_on_elbow():
    curve = np.concatenate([np.linspace(10, 2, 10), np.linspace(2, 1.8, 30)])
    assert 5 <= find_knee_point(curve) <= 15


def test_potential_distances_are_a_metric():
    rng = np.random.default_rng(0)
    operator = row_normalize(rng.random((25, 25)) + np.eye(25))
    distances = potential_distances(operator, t=3)
    assert np.allclose(distances, distances.T)
    assert np.allclose(np.diag(distances), 0.0, atol=1e-8)
    for i, j, k in [(0, 5, 9), (2, 7, 20), (1, 18, 4)]:
        assert distances[i, k] <= distances[i, j] + distances[j, k] + 1e-6


def test_tphate_fit_returns_normalized_distances(kuramoto):
    features = kuramoto["signals"][0]
    result = TPHATE(TPHATEConfig(knn=3, t_max=30)).fit(features)
    assert result.distances.shape == (features.shape[0],) * 2
    assert np.isfinite(result.distances).all()
    assert result.distances.mean() == pytest.approx(1.0, rel=1e-6)
    assert result.t_diffusion >= 1


def test_tphate_respects_fixed_diffusion_time(kuramoto):
    result = TPHATE(TPHATEConfig(knn=3, t_diffusion=4)).fit(kuramoto["signals"][0])
    assert result.t_diffusion == 4


def test_tphate_embedding_shape(kuramoto):
    config = TPHATEConfig(knn=3, t_max=20, n_components=2)
    result = TPHATE(config).fit(kuramoto["signals"][0], embed=True)
    assert result.embedding.shape == (kuramoto["signals"].shape[1], 2)


def test_tphate_rejects_non_matrix_input():
    with pytest.raises(ValueError, match=r"\(T, M\)"):
        TPHATE().fit(np.zeros((3, 4, 5)))


def test_dataset_shapes(dataset, kuramoto):
    n_recordings, n_timepoints, _ = kuramoto["signals"].shape
    assert len(dataset) == n_recordings
    assert dataset.n_timepoints == n_timepoints
    assert dataset.input_dim == dataset.n_nodes * dataset.n_channels
    item = dataset[0]
    assert item.coefficients.shape == (n_timepoints, dataset.n_nodes, dataset.n_channels)
    assert item.distances.shape == (n_timepoints, n_timepoints)


def test_dataset_subset_is_consistent(dataset):
    subset = dataset.subset(np.array([0, 2]))
    assert len(subset) == 2
    assert np.allclose(subset.coefficients[1], dataset.coefficients[2])
    assert subset.distances.shape[0] == 2


def test_dataset_can_skip_tphate(kuramoto):
    dataset = ScatteringTrajectoryDataset(
        signals=kuramoto["signals"][:2],
        adjacency=kuramoto["adjacency"],
        scattering_config=ScatteringConfig(n_scales=2),
        compute_tphate=False,
    )
    assert dataset.distances is None
    assert dataset[0].distances.shape == (1,)


def test_grouped_kfold_keeps_groups_disjoint(kuramoto):
    groups = kuramoto["group"]
    folds = list(grouped_kfold(groups, n_splits=3, seed=0))
    assert len(folds) == 3
    seen = []
    for train_index, valid_index in folds:
        assert set(groups[train_index]).isdisjoint(set(groups[valid_index]))
        seen.extend(valid_index.tolist())
    assert sorted(seen) == list(range(len(groups)))


def test_latent_distances_are_finite_and_differentiable():
    latent = torch.randn(1, 12, 3, requires_grad=True)
    distances = latent_distances(latent)
    distances.sum().backward()
    assert torch.isfinite(latent.grad).all()


def test_tphate_loss_is_zero_at_the_optimum():
    latent = torch.randn(10, 2)
    target = torch.cdist(latent, latent)
    assert float(tphate_loss(latent, target)) == pytest.approx(0.0, abs=1e-6)


def test_autoencoder_accepts_grid_and_flat_input():
    attention = ScatteringAttention(6, 4)
    model = TrajectoryAutoencoder(24, latent_dim=3, hidden_dims=(16,), attention=attention)
    model.eval()  # dropout would make the two paths differ
    grid = torch.randn(7, 6, 4)
    output = model(grid)
    assert output["latent"].shape == (7, 3)
    assert output["reconstruction"].shape == (7, 24)
    flat = model(grid.reshape(7, 24))
    assert torch.allclose(output["latent"], flat["latent"], atol=1e-6)


def test_autoencoder_without_attention_passes_features_through():
    model = TrajectoryAutoencoder(12, latent_dim=2, hidden_dims=(8,), attention=None)
    output = model(torch.randn(5, 12))
    assert output["target"].shape == (5, 12)


def test_training_reduces_the_loss(dataset):
    config = TrainingConfig(
        latent_dim=3,
        hidden_dims=(32,),
        epochs=30,
        batch_size=2,
        timepoints_per_batch=24,
        seed=0,
    )
    model = build_autoencoder(dataset, config)
    model, history = train_autoencoder(dataset, model=model, config=config, verbose=False)
    assert len(history.total) == config.epochs
    # Each epoch samples a random block of timepoints, so compare windows rather
    # than single epochs.
    assert np.mean(history.total[-5:]) < np.mean(history.total[:5])

    trajectories = extract_latent_trajectories(model, dataset)
    assert trajectories.shape == (len(dataset), dataset.n_timepoints, 3)
    assert np.isfinite(trajectories).all()


def test_training_without_tphate_still_runs(kuramoto):
    dataset = ScatteringTrajectoryDataset(
        signals=kuramoto["signals"][:3],
        adjacency=kuramoto["adjacency"],
        scattering_config=ScatteringConfig(n_scales=2),
        compute_tphate=False,
    )
    config = TrainingConfig(
        latent_dim=2, hidden_dims=(16,), epochs=3, batch_size=2, lambda_tphate=0.0
    )
    _, history = train_autoencoder(dataset, config=config, verbose=False)
    assert all(value == 0.0 for value in history.tphate)


def test_checkpoint_round_trip(dataset, tmp_path):
    config = TrainingConfig(latent_dim=3, hidden_dims=(16,), epochs=1, batch_size=2)
    model = build_autoencoder(dataset, config).cpu()
    save_checkpoint(tmp_path / "model.pt", model, config)
    reloaded = load_checkpoint(tmp_path / "model.pt")

    model.eval()
    with torch.no_grad():
        expected = model.encode(dataset[0].coefficients)
        actual = reloaded.encode(dataset[0].coefficients)
    assert torch.allclose(expected, actual, atol=1e-6)
