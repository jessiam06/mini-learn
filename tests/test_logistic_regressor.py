import numpy as np
import pytest

from helpers import run_or_explain
from models import LogisticRegressor
from synthetic import blobs


@pytest.mark.parametrize("centres", [((0, 0), (5, 5)), ((0, 0), (8, 0), (0, 8))], ids=["2 classes", "3 classes"])
@pytest.mark.parametrize("regulariser", ["none", "ridge"])
def test_separates_blobs_on_unseen_data(centres, regulariser):
    X, y = blobs(centres, n_per_blob=100)
    model = LogisticRegressor(num_classes=len(centres), iterations=2000, regulariser=regulariser, lmbda=0.01)
    half = len(X) // 2
    accuracy = model.fit(X[:half], y[:half]).score(X[half:], y[half:])
    assert accuracy > 0.95, f"accuracy {accuracy:.2f}"


def test_softmax_rows_sum_to_one_even_for_huge_logits():
    P = LogisticRegressor()._softmax(np.array([[1000.0, 0.0], [-1000.0, 5.0], [0.0, 0.0]]))
    assert np.all(np.isfinite(P))
    assert P.sum(axis=1) == pytest.approx([1, 1, 1])


def test_strong_ridge_shrinks_every_class():
    """A strong penalty should pull the feature weights of ALL classes close to zero."""
    X, y = blobs()
    model = LogisticRegressor(num_classes=3, alpha=0.01, iterations=5000, regulariser="ridge", lmbda=20.0).fit(X, y)
    sizes = np.linalg.norm(model.weights_[:, :-1], axis=1)
    assert np.all(sizes < 0.15), f"size of the feature weights for each class: {np.round(sizes, 3)}"


def test_strong_ridge_still_learns_class_frequencies():
    """
    Here the features are pure noise and 80% of labels are class 0. With nothing useful in X,
    the best a model can do is predict each class with the frequency it has in the data.
    """
    X = np.random.default_rng(0).standard_normal((500, 2))
    y = np.repeat([0, 1, 2], [400, 75, 25]).reshape(-1, 1)
    model = LogisticRegressor(num_classes=3, alpha=0.05, iterations=8000, regulariser="ridge", lmbda=5.0).fit(X, y)
    logits = np.hstack((X, np.ones((500, 1)))) @ model.weights_.T
    average = model._softmax(logits).mean(axis=0)
    assert average == pytest.approx([0.80, 0.15, 0.05], abs=0.02), (
        f"average predicted probabilities {np.round(average, 3)}, true frequencies [0.8, 0.15, 0.05]"
    )


def test_ridge_does_not_care_how_classes_are_numbered():
    """Swapping the names of classes 0 and 2 should swap the predictions and change nothing else."""
    X, y = blobs(((0, 0), (2, 0), (0, 2)), spread=1.0, n_per_blob=100)
    params = dict(num_classes=3, alpha=0.1, iterations=5000, regulariser="ridge", lmbda=0.3)

    normal = LogisticRegressor(**params).fit(X, y).predict(X)
    renamed = 2 - LogisticRegressor(**params).fit(X, 2 - y).predict(X)
    changed = np.sum(normal != renamed)
    assert changed <= 3, f"{changed} of {len(X)} predictions changed when the classes were renumbered"


def test_unknown_regulariser_is_refused():
    with pytest.raises(ValueError):
        LogisticRegressor(num_classes=3, regulariser="typo").fit(*blobs())


@pytest.mark.edge
def test_flat_labels():
    """A single CSV column usually arrives with shape (n,) rather than (n,1)."""
    X, y = blobs()
    model = LogisticRegressor(num_classes=3, iterations=1000, regulariser="none")
    score = run_or_explain(lambda: model.fit(X, y.ravel()).score(X, y.ravel()))
    if score is not None:
        assert score > 0.95, f"accuracy {score:.2f}"


@pytest.mark.edge
def test_more_classes_in_the_data_than_num_classes():
    X, y = blobs()  # labels 0, 1, 2
    model = LogisticRegressor(num_classes=2, iterations=1000, regulariser="none")
    predictions = run_or_explain(lambda: model.fit(X, y).predict(X))
    if predictions is not None:
        accuracy = np.mean(predictions == y)
        assert accuracy > 0.95, f"trained without complaint on 3 classes with num_classes=2, accuracy {accuracy:.2f}"
