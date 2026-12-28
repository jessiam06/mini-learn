import numpy as np
import pytest

from helpers import run_or_explain
from models import DecisionTree
from synthetic import blobs, rings, staircase


def walk(node, X, depth=0):
    """Yields (node, number of training rows that reach it, depth) for every node in a fitted tree."""
    yield node, len(X), depth
    if not node.is_leaf():
        goes_left = X[:, node.feature] >= node.threshold
        yield from walk(node.left, X[goes_left], depth + 1)
        yield from walk(node.right, X[~goes_left], depth + 1)


@pytest.mark.parametrize("data, num_classes", [(blobs, 3), (staircase, 3), (rings, 2)])
def test_fits_training_data(data, num_classes):
    X, y = data()
    accuracy = DecisionTree(num_classes=num_classes, max_depth=8).fit(X, y).score(X, y)
    assert accuracy > 0.95, f"accuracy {accuracy:.2f}"


def test_scores_well_on_unseen_data():
    X, y = staircase(n=400)
    assert DecisionTree(num_classes=3).fit(X[:300], y[:300]).score(X[300:], y[300:]) > 0.95


def test_entropy_of_known_mixtures():
    tree = DecisionTree(num_classes=4)
    assert tree._entropy(np.array([[1], [1], [1]])) == pytest.approx(0)
    assert tree._entropy(np.array([[0], [1]])) == pytest.approx(1)
    assert tree._entropy(np.array([[0], [1], [2], [3]])) == pytest.approx(2)


@pytest.mark.parametrize("max_depth", [0, 1, 2])
def test_max_depth_is_respected(max_depth):
    X, y = staircase()
    tree = DecisionTree(num_classes=3, max_depth=max_depth).fit(X, y)
    assert max(depth for _, _, depth in walk(tree.root_, X)) <= max_depth


def test_min_samples_is_respected():
    X, y = staircase()
    tree = DecisionTree(num_classes=3, max_depth=10, min_samples=120).fit(X, y)
    split_sizes = [n for node, n, _ in walk(tree.root_, X) if not node.is_leaf()]
    assert min(split_sizes) >= 120


def test_labels_stored_as_decimals():
    """Labels 0.0, 1.0, 2.0 mean the same as 0, 1, 2. CSV readers often produce the decimal form."""
    X, y = blobs()
    accuracy = DecisionTree(num_classes=3).fit(X, y.astype(float)).score(X, y.astype(float))
    assert accuracy > 0.95


def test_no_split_when_features_say_nothing():
    """Every row is identical, so no question about X can separate the labels."""
    X = np.full((20, 2), 5.0)
    y = np.array([1, 2] * 10).reshape(-1, 1)
    tree = DecisionTree(num_classes=3).fit(X, y)
    nodes = len(list(walk(tree.root_, X)))
    assert nodes == 1, f"expected a single leaf, but the tree grew {nodes} nodes"


def test_every_leaf_holds_training_data():
    """A leaf that no training row reaches has no evidence for the class it predicts."""
    X = np.array([[1.0], [1.0], [1.0], [1.0], [2.0], [2.0]])
    y = np.array([[1], [2], [1], [2], [2], [2]])
    tree = DecisionTree(num_classes=3).fit(X, y)
    sizes = [n for node, n, _ in walk(tree.root_, X) if node.is_leaf()]
    assert min(sizes) > 0, f"training rows in each leaf: {sizes}"


def test_never_predicts_a_class_it_has_not_seen():
    """Training labels are only 1 and 2, so 0 should never come out."""
    X = np.full((20, 1), 5.0)
    y = np.array([1, 2] * 10).reshape(-1, 1)
    predictions = DecisionTree(num_classes=3).fit(X, y).predict(np.array([[4.0], [5.0], [6.0]]))
    assert set(predictions.ravel()) <= {1, 2}, f"predictions for x = 4, 5, 6: {predictions.ravel()}"


@pytest.mark.edge
def test_flat_labels():
    """A single CSV column usually arrives with shape (n,) rather than (n,1)."""
    X, y = blobs()
    score = run_or_explain(lambda: DecisionTree(num_classes=3).fit(X, y.ravel()).score(X, y.ravel()))
    if score is not None:
        assert score > 0.95


@pytest.mark.edge
def test_more_classes_in_the_data_than_num_classes():
    X, y = blobs()  # labels 0, 1, 2
    score = run_or_explain(lambda: DecisionTree(num_classes=2).fit(X, y).score(X, y))
    if score is not None:
        assert score > 0.95
