import numpy as np
import pytest

from helpers import cluster_labels, run_or_explain, same_grouping
from models import KMeans
from synthetic import blobs


def test_finds_the_blobs():
    X, y = blobs()
    assert same_grouping(cluster_labels(KMeans(k=3).fit(X), X), y)


def test_centroids_land_on_the_true_centres():
    X, _ = blobs(((0, 0), (8, 0), (0, 8)))
    centroids = KMeans(k=3).fit(X).centroids_
    for centre in ((0, 0), (8, 0), (0, 8)):
        distance = np.min(np.linalg.norm(centroids - centre, axis=1))
        assert distance < 0.5, f"nearest centroid to {centre} is {distance:.2f} away"


def test_labels_from_fit_match_predict():
    X, _ = blobs()
    model = KMeans(k=3).fit(X)
    assert np.array_equal(np.ravel(model.nearest_cluster_), np.ravel(model.predict(X)))


def test_one_cluster_is_the_mean():
    X, _ = blobs()
    assert np.allclose(KMeans(k=1).fit(X).centroids_[0], X.mean(axis=0))


def test_score_is_higher_for_the_right_k():
    X, _ = blobs()
    right, wrong = KMeans(k=3).fit(X).score(X), KMeans(k=2).fit(X).score(X)
    assert right > wrong, f"k=3 (true) scored {right:.3f}, k=2 scored {wrong:.3f}"


@pytest.mark.edge
def test_fewer_distinct_points_than_clusters():
    """20 rows, but only two different points, with k=3."""
    X = np.repeat([[0.0, 0.0], [5.0, 5.0]], 10, axis=0)
    model = run_or_explain(lambda: KMeans(k=3).fit(X))
    if model is not None:
        assert np.all(np.isfinite(model.centroids_)), f"centroids:\n{model.centroids_}"
