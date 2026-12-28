"""Metrics are checked against small examples worked out by hand."""
import numpy as np
import pytest

import metrics

# true 0: predicted 0,0,1    true 1: predicted 1,1,1    true 2: predicted 2,0
Y_TRUE = np.array([0, 0, 0, 1, 1, 1, 2, 2]).reshape(-1, 1)
Y_PRED = np.array([0, 0, 1, 1, 1, 1, 2, 0]).reshape(-1, 1)
C = np.array([[2, 1, 0], [0, 3, 0], [1, 0, 1]])


def test_confusion_matrix():
    assert np.array_equal(metrics.confusion_matrix(Y_TRUE, Y_PRED, 3), C)


def test_accuracy():
    assert metrics.accuracy(C) == pytest.approx(6 / 8)


def test_precision_and_recall():
    assert metrics.precision(C) == pytest.approx([2 / 3, 3 / 4, 1])
    assert metrics.recall(C) == pytest.approx([2 / 3, 1, 1 / 2])


def test_f1():
    assert metrics.f1_score(C) == pytest.approx([2 / 3, 6 / 7, 2 / 3])


def test_r_squared():
    y = np.array([[1.0], [2.0], [3.0], [4.0]])
    assert metrics.r_squared(y, y) == pytest.approx(1)
    assert metrics.r_squared(y, np.full_like(y, 2.5)) == pytest.approx(0), "always predicting the mean scores 0"
    assert metrics.r_squared(y, y + 1) == pytest.approx(0.2)  # 1 - 4/5


def test_adjusted_r_squared():
    y = np.array([[1.0], [2.0], [3.0], [4.0]])
    assert metrics.adjusted_r_squared(y, y + 1, d=1) == pytest.approx(-0.2)  # 1 - 0.8 * 3/2


@pytest.mark.parametrize("shape", [(-1,), (-1, 1)], ids=["labels (n,)", "labels (n,1)"])
def test_silhouette_by_hand(shape):
    """
    Points 0 and 1 form one cluster, 10 and 11 the other. For each point:
        a = mean distance to the OTHER points in its own cluster
        b = mean distance to the points in the nearest other cluster
        s = (b - a) / max(a, b)
    Point 0:  a = 1, b = (10 + 11)/2 = 10.5, s = 9.5/10.5
    Point 1:  a = 1, b = (9 + 10)/2  = 9.5,  s = 8.5/9.5
    Points 10 and 11 mirror them, so the average is (9.5/10.5 + 8.5/9.5) / 2 = 0.8997
    """
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = np.array([0, 0, 1, 1]).reshape(shape)
    assert metrics.silhouette(X, labels, 2) == pytest.approx(0.8997, abs=1e-4)


@pytest.mark.edge
def test_silhouette_with_a_single_point_cluster():
    """
    By convention a point alone in its cluster scores 0.
    Points 0 and 1 have a = 1 and b = 10 and 9, so the average is (9/10 + 8/9 + 0) / 3 = 0.5963
    """
    X = np.array([[0.0], [1.0], [10.0]])
    assert metrics.silhouette(X, np.array([0, 0, 1]), 2) == pytest.approx(0.5963, abs=1e-4)


@pytest.mark.edge
def test_f1_when_a_class_is_never_predicted():
    """Class 1 exists but is never predicted. It should score 0, so that averages still work."""
    f1 = metrics.f1_score(np.array([[5, 0], [2, 0]]))
    assert f1 == pytest.approx([10 / 12, 0]), f"f1 per class: {f1}"
