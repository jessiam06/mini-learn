import numpy as np
import pytest

from helpers import cluster_labels, same_grouping
from models import GaussianMixture
from synthetic import blobs


def test_finds_the_blobs():
    X, y = blobs()
    assert same_grouping(cluster_labels(GaussianMixture(k=3).fit(X), X), y)


def test_probabilities_sum_to_one():
    """The docstring says predict() returns probabilities. If you change that on purpose, change this test too."""
    X, _ = blobs()
    R = GaussianMixture(k=3).fit(X).predict(X)
    assert R.shape == (len(X), 3)
    assert np.allclose(R.sum(axis=1), 1)


def test_recovers_weights_means_and_covariances():
    """One wide flat cluster with 75% of the points, one narrow tall cluster with 25%."""
    rng = np.random.default_rng(0)
    covariances = np.array([[[4.0, 0.0], [0.0, 0.25]], [[0.25, 0.0], [0.0, 1.0]]])
    X = np.vstack((
        rng.multivariate_normal([0, 0], covariances[0], 1500),
        rng.multivariate_normal([0, 10], covariances[1], 500),
    ))
    model = GaussianMixture(k=2).fit(X)
    order = np.argsort(model.mus_[:, 1])  # cluster numbers are arbitrary, so sort by height
    assert np.allclose(model.pis_[order], [0.75, 0.25], atol=0.02)
    assert np.allclose(model.mus_[order], [[0, 0], [0, 10]], atol=0.2)
    assert np.allclose(model.covs_[order], covariances, atol=0.4)


def test_score_is_higher_for_the_right_k():
    X, _ = blobs()
    right, wrong = GaussianMixture(k=3).fit(X).score(X), GaussianMixture(k=2).fit(X).score(X)
    assert right > wrong, f"k=3 (true) scored {right:.3f}, k=2 scored {wrong:.3f}"


@pytest.mark.edge
def test_large_units():
    """The same blobs measured in units 1000 times smaller, like metres to millimetres. The groups are unchanged."""
    X, y = blobs()
    X = X * 1000
    model = GaussianMixture(k=3).fit(X)
    assert np.all(np.isfinite(model.mus_)), f"means after fitting:\n{model.mus_}"
    assert same_grouping(cluster_labels(model, X), y)


@pytest.mark.edge
def test_point_far_from_every_cluster():
    """Predicting for a point far away should still give probabilities."""
    X, _ = blobs()
    R = GaussianMixture(k=3).fit(X).predict(np.array([[500.0, 500.0]]))
    assert np.all(np.isfinite(R)), f"predict() returned {R}"
