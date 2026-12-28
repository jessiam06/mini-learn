"""
These tests don't assume which number means "noise". They only check which points
share a label, so they work with whichever convention you settle on.
"""
import numpy as np
import pytest

from helpers import same_grouping
from models import DBSCAN
from synthetic import blobs, rings


def test_finds_two_rings():
    """The case DBSCAN exists for: clusters that KMeans can't separate."""
    X, y = rings()
    labels = DBSCAN(epsilon=0.5, min_pts=3).fit(X).labels_
    assert same_grouping(labels, y), f"labels found: {np.unique(labels)}"


@pytest.mark.parametrize("outlier_position", ["first", "last"])
def test_outliers_are_kept_apart_from_clusters(outlier_position):
    """Two tight clusters and two lone points. The lone points must not share a label with a cluster."""
    X, y = blobs(((0, 0), (10, 0)), spread=0.2, n_per_blob=30)
    outliers = np.array([[50.0, 50.0], [-50.0, 50.0]])
    if outlier_position == "first":
        X, is_outlier = np.vstack((outliers, X)), np.r_[[True] * 2, [False] * 60]
    else:
        X, is_outlier = np.vstack((X, outliers)), np.r_[[False] * 60, [True] * 2]

    labels = np.ravel(DBSCAN(epsilon=1.5, min_pts=4).fit(X).labels_)
    assert same_grouping(labels[~is_outlier], y), "the two clusters themselves were not found"
    shared = set(labels[is_outlier]) & set(labels[~is_outlier])
    assert not shared, f"label {shared} is used both for lone points and for a cluster"


@pytest.mark.parametrize("edge_position", ["first", "last"])
def test_edge_point_joins_its_cluster(edge_position):
    """
    On a line, with epsilon=1 and min_pts=4:
        -0.5   0   0.5   1.0      1.9                    50
    1.9 has too few neighbours to be a core point, but it is within epsilon of 1.0, which is one.
    """
    line = [-0.5, 0.0, 0.5, 1.0]
    line = [1.9] + line + [50.0] if edge_position == "first" else line + [1.9, 50.0]
    X = np.array(line).reshape(-1, 1)
    labels = dict(zip(line, np.ravel(DBSCAN(epsilon=1.0, min_pts=4).fit(X).labels_)))
    summary = f"labels by position: { {point: int(label) for point, label in labels.items()} }"
    assert labels[1.9] == labels[1.0], summary
    assert labels[1.9] != labels[50.0], summary


def test_all_noise():
    """Points too spread out to form any cluster should all get the same label."""
    X = np.arange(10).reshape(-1, 1) * 100.0
    assert len(np.unique(DBSCAN(epsilon=1.0, min_pts=3).fit(X).labels_)) == 1


def test_large_cluster():
    """2000 points in one line, each touching the next. An ordinary dataset size."""
    X = np.arange(2000).reshape(-1, 1) * 0.1
    try:
        labels = DBSCAN(epsilon=0.35, min_pts=3).fit(X).labels_
    except RecursionError as error:
        pytest.fail(f"fit() crashed on 2000 points: RecursionError: {error}")
    assert len(np.unique(labels)) == 1
