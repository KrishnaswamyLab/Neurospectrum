"""Tests for the spatial module: graphs, scattering, attention."""

import numpy as np
import pytest
import torch

from neurospectrum.config import ScatteringConfig
from neurospectrum.data.graphs import hexagonal_lattice, knn_graph, lazy_random_walk
from neurospectrum.spatial.attention import AttentiveScattering, ScatteringAttention
from neurospectrum.spatial.scattering import (
    GraphScattering,
    diffusion_wavelets,
    n_scattering_channels,
    scattering_channel_names,
)


@pytest.fixture
def lattice():
    return hexagonal_lattice(4, 4)


def test_hexagonal_lattice_has_six_neighbours(lattice):
    adjacency, coordinates = lattice
    assert adjacency.shape == (16, 16)
    assert coordinates.shape == (16, 2)
    assert np.allclose(adjacency, adjacency.T)
    assert adjacency.diagonal().sum() == 0
    assert adjacency.sum(axis=0).max() == 6  # interior nodes


def test_lazy_random_walk_is_column_stochastic(lattice):
    walk = lazy_random_walk(lattice[0])
    assert np.allclose(walk.sum(axis=0), 1.0)
    assert (walk >= 0).all()


def test_lazy_random_walk_handles_isolated_nodes():
    adjacency = np.zeros((3, 3))
    adjacency[0, 1] = adjacency[1, 0] = 1.0
    walk = lazy_random_walk(adjacency)
    assert np.isfinite(walk).all()
    assert walk[2, 2] == pytest.approx(0.5)


def test_knn_graph_is_symmetric():
    coordinates = np.random.default_rng(0).normal(size=(20, 3))
    adjacency = knn_graph(coordinates, k=4)
    assert np.allclose(adjacency, adjacency.T)
    assert adjacency.sum(axis=1).min() >= 4


def test_wavelet_bank_shape_and_zero_sum(lattice):
    filters = diffusion_wavelets(lattice[0], n_scales=4)
    assert filters.shape == (5, 16, 16)
    # Every band-pass filter is a difference of powers of R, so its columns sum
    # to zero (R is column-stochastic).
    assert np.allclose(filters.sum(axis=1), 0.0, atol=1e-10)


def test_channel_count_matches_names():
    for scales in (1, 2, 4):
        for order in (0, 1, 2):
            names = scattering_channel_names(scales, order)
            assert len(names) == n_scattering_channels(scales, order)
    assert n_scattering_channels(4, 2) == 16


def test_scattering_shapes_and_zeroth_order(lattice):
    adjacency, _ = lattice
    scattering = GraphScattering(adjacency, ScatteringConfig(n_scales=4, max_order=2))
    signal = torch.as_tensor(
        np.random.default_rng(0).normal(size=(30, 16)).astype(np.float32)
    )
    coefficients = scattering(signal)
    assert coefficients.shape == (30, 16, 16)
    assert scattering.output_dim == 16 * 16
    assert torch.allclose(coefficients[..., 0], signal)


def test_scattering_is_permutation_equivariant(lattice):
    adjacency, _ = lattice
    rng = np.random.default_rng(1)
    signal = rng.normal(size=(12, 16)).astype(np.float32)
    permutation = rng.permutation(16)

    plain = GraphScattering(adjacency, ScatteringConfig(n_scales=3))
    permuted = GraphScattering(
        adjacency[np.ix_(permutation, permutation)], ScatteringConfig(n_scales=3)
    )
    reference = plain(torch.as_tensor(signal))
    shuffled = permuted(torch.as_tensor(signal[:, permutation]))
    assert torch.allclose(shuffled, reference[:, permutation], atol=1e-5)


def test_transform_numpy_matches_forward(lattice):
    adjacency, _ = lattice
    scattering = GraphScattering(adjacency, ScatteringConfig(n_scales=3))
    signals = np.random.default_rng(2).normal(size=(3, 20, 16)).astype(np.float32)
    batched = scattering.transform_numpy(signals, batch_size=7)
    assert batched.shape == (3, 20, 16, scattering.n_channels)
    single = scattering(torch.as_tensor(signals[0])).numpy()
    assert np.allclose(batched[0], single, atol=1e-5)


def test_scattering_rejects_wrong_node_count(lattice):
    scattering = GraphScattering(lattice[0])
    with pytest.raises(ValueError, match="nodes"):
        scattering(torch.zeros(5, 9))


@pytest.mark.parametrize("mode", ["node", "channel", "node_channel"])
def test_attention_starts_near_uniform_and_is_positive(mode):
    attention = ScatteringAttention(16, 11, mode=mode)
    weights = attention.weights()
    assert (weights > 0).all()
    assert 0.7 < float(weights.mean()) < 1.3


def test_attention_importance_shapes():
    attention = ScatteringAttention(16, 11, mode="node_channel")
    importance = attention.importance()
    assert importance["grid"].shape == (16, 11)
    assert importance["node"].shape == (16,)
    assert importance["channel"].shape == (11,)


def test_attention_scales_coefficients():
    attention = ScatteringAttention(4, 3, mode="node")
    with torch.no_grad():
        attention.logits.fill_(float(np.log(np.e ** 2 - 1)))  # softplus -> 2
    coefficients = torch.ones(5, 4, 3)
    assert torch.allclose(attention(coefficients), 2 * coefficients, atol=1e-5)


def test_attention_rejects_mismatched_grid():
    attention = ScatteringAttention(4, 3)
    with pytest.raises(ValueError, match="trailing shape"):
        attention(torch.zeros(2, 5, 3))


def test_attentive_scattering_flattens(lattice):
    scattering = GraphScattering(lattice[0], ScatteringConfig(n_scales=2))
    module = AttentiveScattering(scattering)
    signal = torch.zeros(7, 16)
    assert module(signal).shape == (7, scattering.output_dim)
    assert module(signal, flatten=False).shape == (7, 16, scattering.n_channels)


def test_attention_gradients_flow(lattice):
    scattering = GraphScattering(lattice[0], ScatteringConfig(n_scales=2))
    module = AttentiveScattering(scattering)
    module(torch.randn(6, 16)).sum().backward()
    assert module.attention.logits.grad is not None
    assert torch.isfinite(module.attention.logits.grad).all()
