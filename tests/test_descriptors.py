"""Tests for the trajectory descriptor codebase.

Each descriptor is checked against a case with a known closed-form answer: the
curvature of a circle is ``1/r``, the second-order signature of a closed loop is
its signed area, and a circular point cloud has exactly one persistent 1-cycle.
"""

import numpy as np
import pytest
import torch

from trajectory_descriptors.curvature import (
    DifferentiableCurvature,
    circle_fit_curvature,
    curvature_summary,
)
from trajectory_descriptors.evaluate import ablate_blocks, cross_validate, grouped_kfold
from trajectory_descriptors.models import (
    DescriptorPredictor,
    EndToEndPredictor,
)
from trajectory_descriptors.path_signature import (
    PathSignature,
    path_signature,
    path_signature_numpy,
    signature_dim,
)
from trajectory_descriptors.persistence import (
    _h0_from_mst,
    _pairwise_distances,
    betti_curve,
    betti_curves,
    diagram_summary,
    persistence_diagrams,
    topological_features,
    topological_feature_dim,
)
from trajectory_descriptors.pipeline import (
    DescriptorSettings,
    build_feature_matrix,
    descriptor_dims,
    extract_descriptors,
    standardize_columns,
)
from trajectory_descriptors.rnn import RNNSummary

RADIUS = 3.0


@pytest.fixture(scope="module")
def circle():
    angle = np.linspace(0, 2 * np.pi, 200)
    return np.stack(
        [RADIUS * np.cos(angle), RADIUS * np.sin(angle), np.zeros_like(angle)], axis=1
    )


@pytest.fixture(scope="module")
def trajectories():
    rng = np.random.default_rng(0)
    time = np.linspace(0, 4 * np.pi, 60)
    stack = []
    for scale in np.linspace(0.5, 2.0, 12):
        stack.append(
            np.stack(
                [scale * np.cos(time), scale * np.sin(time), 0.1 * time], axis=1
            )
            + 0.01 * rng.normal(size=(60, 3))
        )
    return np.stack(stack)


# --------------------------------------------------------------------------- #
# curvature
# --------------------------------------------------------------------------- #


def test_circle_fit_curvature_recovers_one_over_r(circle):
    curvature = circle_fit_curvature(circle, window_frac=0.1)
    finite = curvature[np.isfinite(curvature)]
    assert finite.size > 100
    assert finite.mean() == pytest.approx(1 / RADIUS, abs=1e-3)
    assert finite.std() < 1e-3


def test_circle_fit_curvature_is_zero_on_a_straight_line():
    time = np.linspace(0, 10, 200)
    line = np.stack([time, 2 * time, -time], axis=1)
    curvature = circle_fit_curvature(line, window_frac=0.1)
    assert np.nanmax(np.abs(curvature)) < 1e-6


def test_circle_fit_curvature_drops_edges(circle):
    curvature = circle_fit_curvature(circle, window_frac=0.1, drop_edges=True)
    assert np.isnan(curvature[0]) and np.isnan(curvature[-1])
    filled = circle_fit_curvature(circle, window_frac=0.1, drop_edges=False)
    assert np.isfinite(filled[0])


def test_curvature_summary_is_fixed_width():
    assert curvature_summary(np.array([np.nan, np.nan]), n_bins=8).shape == (12,)
    assert curvature_summary(np.linspace(0, 1, 50), n_bins=8).shape == (12,)


def test_differentiable_curvature_matches_circle(circle):
    module = DifferentiableCurvature(drop_edges=5)
    values = module(torch.as_tensor(circle[None], dtype=torch.float64))
    assert values.shape == (1, circle.shape[0] - 10)
    assert float(values.mean()) == pytest.approx(1 / RADIUS, abs=2e-2)


def test_differentiable_curvature_backprops(circle):
    trajectory = torch.as_tensor(circle[None], dtype=torch.float32).requires_grad_(True)
    DifferentiableCurvature(drop_edges=3)(trajectory).sum().backward()
    assert torch.isfinite(trajectory.grad).all()


def test_differentiable_curvature_rejects_2d():
    with pytest.raises(ValueError, match=r"\(B, T, d\)"):
        DifferentiableCurvature()(torch.zeros(10, 3))


# --------------------------------------------------------------------------- #
# path signatures
# --------------------------------------------------------------------------- #


def test_signature_of_a_straight_segment():
    segment = torch.tensor([[[0.0, 0.0], [2.0, 3.0]]])
    signature = path_signature(segment, depth=2, normalize=False)
    # level 1 = displacement, level 2 = dz (x) dz / 2
    expected = torch.tensor([[2.0, 3.0, 2.0, 3.0, 3.0, 4.5]])
    assert torch.allclose(signature, expected, atol=1e-6)


def test_signature_is_invariant_to_resampling():
    coarse = torch.tensor([[[0.0, 0.0], [2.0, 3.0]]])
    fine = torch.tensor([[[0.0, 0.0], [0.5, 0.75], [1.0, 1.5], [2.0, 3.0]]])
    assert torch.allclose(
        path_signature(coarse, depth=3, normalize=False),
        path_signature(fine, depth=3, normalize=False),
        atol=1e-5,
    )


def test_second_order_signature_is_the_signed_area():
    angle = np.linspace(0, 2 * np.pi, 500)
    loop = torch.as_tensor(
        np.stack([np.cos(angle), np.sin(angle)], axis=1)[None], dtype=torch.float64
    )
    signature = path_signature(loop, depth=2, normalize=False)[0]
    area = 0.5 * (signature[3] - signature[4])  # 0.5 * (S^12 - S^21)
    assert float(area) == pytest.approx(np.pi, abs=1e-3)


def test_signature_dimensions():
    assert signature_dim(3, 3) == 3 + 9 + 27
    values = path_signature_numpy(np.random.default_rng(0).normal(size=(40, 3)), depth=3)
    assert values.shape == (signature_dim(3, 3),)


def test_signature_of_degenerate_path_is_zero():
    assert torch.allclose(path_signature(torch.zeros(1, 1, 3), depth=2), torch.zeros(1, 12))


def test_path_signature_module_projects_and_backprops():
    module = PathSignature(8, depth=2, project_dim=3)
    assert module.output_dim == signature_dim(3, 2)
    trajectory = torch.randn(4, 20, 8, requires_grad=True)
    module(trajectory).sum().backward()
    assert torch.isfinite(trajectory.grad).all()


# --------------------------------------------------------------------------- #
# persistent homology
# --------------------------------------------------------------------------- #


def test_circle_has_one_persistent_loop(circle):
    diagrams = persistence_diagrams(circle[::2, :2], max_dim=1)
    assert diagrams[0].shape[0] == 100
    persistence = diagrams[1][:, 1] - diagrams[1][:, 0]
    assert persistence.max() > RADIUS / 2


def test_h0_diagram_has_one_essential_class(circle):
    diagram = persistence_diagrams(circle[::4], max_dim=0)[0]
    assert np.isinf(diagram[:, 1]).sum() == 1
    assert np.allclose(diagram[:, 0], 0.0)


def test_mst_fallback_matches_the_backend(circle):
    points = circle[::4, :2]
    fallback = _h0_from_mst(_pairwise_distances(points))
    backend = persistence_diagrams(points, max_dim=0)[0]
    assert np.allclose(np.sort(fallback[:, 1]), np.sort(backend[:, 1]), atol=1e-8)


def test_betti_curve_counts_features():
    diagram = np.array([[0.0, 1.0], [0.5, 2.0]])
    grid = np.array([0.0, 0.75, 1.5, 3.0])
    assert np.allclose(betti_curve(diagram, grid), [1.0, 2.0, 1.0, 0.0])


def test_betti_curve_of_empty_diagram_is_zero():
    assert np.allclose(betti_curve(np.zeros((0, 2)), np.linspace(0, 1, 5)), 0.0)


def test_betti_curves_decay(circle):
    curves = betti_curves(circle[::2, :2], max_dim=1, resolution=32)
    assert curves["H0"][0] == 100
    assert curves["H0"][-1] <= 1
    assert curves["H1"].max() >= 1


def test_diagram_summary_ignores_infinite_bars():
    diagram = np.array([[0.0, 1.0], [0.0, 3.0], [0.0, np.inf]])
    summary = diagram_summary(diagram)
    assert summary.shape == (6,)
    assert summary[4] == 2  # two finite features
    assert summary[5] == 3  # largest finite death


def test_topological_feature_width(trajectories):
    features = topological_features(trajectories[0], max_dim=1, resolution=32)
    assert features.shape == (topological_feature_dim(1, 32),)
    assert np.isfinite(features).all()


# --------------------------------------------------------------------------- #
# rnn
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("cell", ["lstm", "gru", "rnn"])
def test_rnn_summary_output_dim(cell, trajectories):
    module = RNNSummary(3, hidden_dim=8, cell=cell)
    embeddings = module.embed(trajectories)
    assert embeddings.shape == (len(trajectories), module.output_dim) == (12, 16)


def test_rnn_summary_unidirectional():
    module = RNNSummary(4, hidden_dim=6, bidirectional=False, num_layers=1)
    assert module(torch.randn(3, 15, 4)).shape == (3, 6)


def test_rnn_rejects_unknown_cell():
    with pytest.raises(ValueError, match="recurrent cell"):
        RNNSummary(3, cell="transformer")


# --------------------------------------------------------------------------- #
# pipeline
# --------------------------------------------------------------------------- #


def test_extract_descriptors_widths(trajectories):
    settings = DescriptorSettings(
        signature_dim=3, betti_resolution=32, curvature_summary_bins=8
    )
    descriptors = extract_descriptors(trajectories, settings=settings)
    expected = descriptor_dims(3, settings)
    for name, width in expected.items():
        assert descriptors[name].shape == (len(trajectories), width)
    assert "curvature_profiles" in descriptors


def test_extract_descriptors_honours_disabled_blocks(trajectories):
    settings = DescriptorSettings(use_betti=False, use_path_signature=False)
    descriptors = extract_descriptors(trajectories, settings=settings)
    assert "betti" not in descriptors
    assert "path_signature" not in descriptors
    assert "curvature" in descriptors


def test_build_feature_matrix_has_no_nans(trajectories):
    descriptors = extract_descriptors(
        trajectories, settings=DescriptorSettings(betti_resolution=16)
    )
    matrix, names = build_feature_matrix(descriptors)
    assert matrix.shape[0] == len(trajectories)
    assert len(names) == matrix.shape[1]
    assert np.isfinite(matrix).all()


def test_build_feature_matrix_rejects_missing_blocks():
    with pytest.raises(ValueError, match="none of the requested blocks"):
        build_feature_matrix({"curvature": np.zeros((3, 2))}, blocks=["rnn"])


def test_standardize_columns_zeroes_degenerate_columns():
    train = np.column_stack([np.arange(10.0), np.full(10, 5.0)])
    valid = np.column_stack([np.arange(10.0, 15.0), np.full(5, 42.0)])
    standardized_train, standardized_valid = standardize_columns(train, valid)
    assert standardized_train[:, 0].std() == pytest.approx(1.0, rel=1e-5)
    # The constant column carries no signal and must not be amplified.
    assert np.allclose(standardized_valid[:, 1], 0.0)
    assert np.abs(standardized_valid).max() < 10


def test_extract_descriptors_rejects_wrong_rank():
    with pytest.raises(ValueError, match=r"\(S, T, d\)"):
        extract_descriptors(np.zeros((10, 3)))


# --------------------------------------------------------------------------- #
# downstream
# --------------------------------------------------------------------------- #


def test_cross_validate_regression_beats_the_mean(trajectories):
    targets = np.linspace(0.5, 2.0, 12).astype(np.float32)
    descriptors = extract_descriptors(
        trajectories, settings=DescriptorSettings(betti_resolution=16)
    )
    matrix, _ = build_feature_matrix(descriptors)
    # Each recording is its own group, so the folds interpolate within the
    # target range rather than extrapolating past its ends.
    result = cross_validate(
        matrix,
        targets,
        groups=None,
        task="regression",
        n_splits=3,
        epochs=300,
        batch_size=4,
        verbose=False,
    )
    assert len(result.scores) == 3
    assert np.isfinite(result.mean)
    # The trajectories differ only in radius, which the descriptors encode, so
    # the model must beat predicting the global mean.
    assert result.mean < targets.var()


def test_cross_validate_classification_reports_accuracy(trajectories):
    labels = (np.arange(12) >= 6).astype(np.int64)
    groups = np.repeat(np.arange(6), 2)
    descriptors = extract_descriptors(
        trajectories, settings=DescriptorSettings(betti_resolution=16)
    )
    matrix, _ = build_feature_matrix(descriptors)
    result = cross_validate(
        matrix,
        labels,
        groups=groups,
        task="classification",
        n_splits=3,
        epochs=50,
        batch_size=4,
        verbose=False,
    )
    assert result.metric == "accuracy"
    assert 0.0 <= result.mean <= 1.0


def test_ablate_blocks_covers_every_block(trajectories):
    targets = np.linspace(0.5, 2.0, 12).astype(np.float32)
    descriptors = extract_descriptors(
        trajectories, settings=DescriptorSettings(betti_resolution=16)
    )
    results = ablate_blocks(
        descriptors,
        targets,
        groups=np.repeat(np.arange(6), 2),
        n_splits=3,
        epochs=20,
        batch_size=4,
        verbose=False,
    )
    assert set(results) == {"curvature", "path_signature", "betti", "all"}


def test_grouped_kfold_partitions_the_data():
    groups = np.repeat(np.arange(9), 2)
    covered = []
    for train_index, valid_index in grouped_kfold(groups, n_splits=3, seed=0):
        assert set(groups[train_index]).isdisjoint(set(groups[valid_index]))
        covered.extend(valid_index.tolist())
    assert sorted(covered) == list(range(18))


def test_descriptor_predictor_losses():
    regressor = DescriptorPredictor(10, output_dim=1, hidden_dims=(8,))
    loss = regressor.loss(regressor(torch.randn(4, 10)), torch.randn(4))
    assert torch.isfinite(loss)

    classifier = DescriptorPredictor(10, output_dim=3, hidden_dims=(8,), task="classification")
    loss = classifier.loss(classifier(torch.randn(4, 10)), torch.tensor([0, 1, 2, 1]))
    assert torch.isfinite(loss)


def test_descriptor_predictor_rejects_unknown_task():
    with pytest.raises(ValueError, match="unknown task"):
        DescriptorPredictor(4, task="clustering")


def test_end_to_end_predictor_backprops_into_the_encoder():
    encoder = torch.nn.Linear(6, 4)
    model = EndToEndPredictor(
        encoder,
        latent_dim=4,
        n_timepoints=30,
        output_dim=1,
        signature_dim=3,
        rnn_hidden_dim=8,
        curvature_drop_edges=3,
        hidden_dims=(16,),
    )
    output = model(torch.randn(5, 30, 6))
    assert output["prediction"].shape == (5, 1)
    assert output["features"].shape[1] == model.feature_dim
    model.loss(output["prediction"], torch.randn(5)).backward()
    assert encoder.weight.grad is not None
    assert torch.isfinite(encoder.weight.grad).all()


def test_end_to_end_predictor_needs_a_descriptor():
    with pytest.raises(ValueError, match="at least one descriptor"):
        EndToEndPredictor(
            torch.nn.Identity(),
            latent_dim=4,
            n_timepoints=20,
            use_curvature=False,
            use_path_signature=False,
            use_rnn=False,
        )


def test_end_to_end_predictor_accepts_extra_features():
    model = EndToEndPredictor(
        torch.nn.Linear(6, 4),
        latent_dim=4,
        n_timepoints=20,
        use_curvature=False,
        use_rnn=False,
        signature_dim=2,
        extra_feature_dim=7,
        hidden_dims=(8,),
    )
    output = model(torch.randn(3, 20, 6), extra=torch.randn(3, 7))
    assert output["prediction"].shape == (3, 1)
