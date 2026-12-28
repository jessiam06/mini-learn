"""Behaviour every model should share, whatever algorithm is inside."""
import numpy as np
import pytest

from models import DBSCAN, DecisionTree, GaussianMixture, KMeans, LinearRegressor, LogisticRegressor
from synthetic import blobs, linear_data

# name: (function that builds an unfitted model, kind of model)
MODELS = {
    "LinearRegressor": (lambda: LinearRegressor(), "regressor"),
    "LogisticRegressor": (lambda: LogisticRegressor(num_classes=3), "classifier"),
    "DecisionTree": (lambda: DecisionTree(num_classes=3), "classifier"),
    "KMeans": (lambda: KMeans(k=3), "clusterer"),
    "GaussianMixture": (lambda: GaussianMixture(k=3), "clusterer"),
    "DBSCAN": (lambda: DBSCAN(epsilon=1.5, min_pts=4), "clusterer"),
}
# DBSCAN deliberately has no predict() or score()
WITH_PREDICT = [name for name in MODELS if name != "DBSCAN"]


def make(name):
    """Returns (unfitted model, arguments for fit). Clusterers take X only, the rest take X and y."""
    build, kind = MODELS[name]
    if kind == "regressor":
        return build(), linear_data()
    X, y = blobs()
    return build(), (X,) if kind == "clusterer" else (X, y)


@pytest.mark.parametrize("name", MODELS)
def test_get_params_can_rebuild_the_model(name):
    model, _ = make(name)
    rebuilt = type(model)(**model.get_params())
    assert rebuilt.get_params() == model.get_params()


@pytest.mark.parametrize("name", MODELS)
def test_set_params_updates_value_and_returns_self(name):
    model, _ = make(name)
    param = list(model.get_params())[-1]
    assert model.set_params(**{param: 7}) is model
    assert model.get_params()[param] == 7


@pytest.mark.parametrize("name", MODELS)
def test_set_params_rejects_unknown_name(name):
    model, _ = make(name)
    with pytest.raises(ValueError):
        model.set_params(not_a_real_parameter=1)


@pytest.mark.parametrize("name", MODELS)
def test_fit_returns_self_and_leaves_data_alone(name):
    model, data = make(name)
    originals = [array.copy() for array in data]
    assert model.fit(*data) is model
    for before, after in zip(originals, data):
        assert np.array_equal(before, after), "fit() modified the caller's data"


@pytest.mark.parametrize("name", WITH_PREDICT)
def test_predict_before_fit_is_refused(name):
    model, data = make(name)
    with pytest.raises(RuntimeError):
        model.predict(data[0])


@pytest.mark.parametrize("name", WITH_PREDICT)
def test_predict_gives_one_row_per_example(name):
    model, data = make(name)
    out = model.fit(*data).predict(data[0])
    n = data[0].shape[0]
    assert out.ndim == 2 and out.shape[0] == n, f"expected {n} rows in a 2-D array, got shape {out.shape}"


@pytest.mark.parametrize("name", WITH_PREDICT)
def test_score_returns_one_good_number(name):
    """The data is easy, so every model should score well above 0.6 (the best possible is 1)."""
    model, data = make(name)
    score = model.fit(*data).score(*data)
    assert np.ndim(score) == 0, f"score() should be a single number, got shape {np.shape(score)}"
    assert 0.6 < score <= 1, f"score() returned {score}"
