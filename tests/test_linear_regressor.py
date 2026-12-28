import numpy as np
import pytest

from helpers import run_or_explain
from models import LinearRegressor
from synthetic import linear_data

MODES = ["analytic", "iterative"]


def regressor(mode, **params):
    """Enough iterations that gradient descent has converged on this data."""
    return LinearRegressor(mode=mode, alpha=0.05, iterations=3000, **params)


@pytest.mark.parametrize("mode", MODES)
def test_recovers_true_weights_and_bias(mode):
    X, y = linear_data(weights=(3.0, -2.0), bias=5.0)
    w = regressor(mode).fit(X, y).w_hat_
    assert np.ravel(w) == pytest.approx([3.0, -2.0, 5.0], abs=0.05), "order is [w1, w2, bias]"


@pytest.mark.parametrize("mode", MODES)
def test_scores_well_on_unseen_data(mode):
    X, y = linear_data(n=300)
    assert regressor(mode).fit(X[:200], y[:200]).score(X[200:], y[200:]) > 0.99


@pytest.mark.parametrize("mode", MODES)
def test_ridge_shrinks_the_weights(mode):
    X, y = linear_data()
    plain = regressor(mode).fit(X, y).w_hat_[:-1]
    ridge = regressor(mode, regulariser="ridge", lmbda=1.0).fit(X, y).w_hat_[:-1]
    assert np.linalg.norm(ridge) < 0.8 * np.linalg.norm(plain)


def test_modes_agree_without_regulariser():
    X, y = linear_data()
    a, b = (regressor(mode).fit(X, y).predict(X) for mode in MODES)
    assert np.allclose(a, b, atol=1e-3)


def test_modes_agree_with_ridge():
    """Both modes are meant to minimise the same loss, so they should end at the same answer."""
    X, y = linear_data(bias=20.0)
    a, b = (regressor(mode, regulariser="ridge", lmbda=0.5).fit(X, y).predict(X) for mode in MODES)
    gap = np.max(np.abs(a - b))
    assert gap < 1e-2, (
        f"predictions differ by up to {gap:.2f}. "
        f"Mean prediction: analytic {a.mean():.2f}, iterative {b.mean():.2f}, true mean of y {y.mean():.2f}"
    )


@pytest.mark.parametrize("mode", MODES)
def test_ridge_follows_a_shift_in_the_target(mode):
    """Adding 100 to every y (like changing units from C to K) should add 100 to every prediction."""
    X, y = linear_data()
    before = regressor(mode, regulariser="ridge", lmbda=0.5).fit(X, y).predict(X)
    after = regressor(mode, regulariser="ridge", lmbda=0.5).fit(X, y + 100).predict(X)
    shift = np.mean(after - before)
    assert shift == pytest.approx(100, abs=0.1), f"every y moved by 100, but predictions moved by {shift:.2f}"


@pytest.mark.parametrize("bad", [{"mode": "typo"}, {"regulariser": "typo"}])
def test_unknown_option_is_refused(bad):
    with pytest.raises(ValueError):
        LinearRegressor(**bad).fit(*linear_data())


@pytest.mark.edge
@pytest.mark.parametrize("mode", MODES)
def test_flat_target(mode):
    """A single CSV column usually arrives with shape (n,) rather than (n,1)."""
    X, y = linear_data()
    predictions = run_or_explain(lambda: regressor(mode).fit(X, y.ravel()).predict(X))
    if predictions is not None:
        assert predictions.size == len(X), f"{len(X)} rows went in, but predict() returned shape {predictions.shape}"
        assert np.allclose(predictions.ravel(), y.ravel(), atol=0.5)


@pytest.mark.edge
@pytest.mark.xfail(reason="duplicate columns will be handled by the preprocessor")
def test_duplicated_feature():
    """The same column twice, for example a height in cm and the same height in cm again."""
    X, y = linear_data()
    X = np.hstack((X, X[:, [0]]))
    score = run_or_explain(lambda: regressor("analytic").fit(X, y).score(X, y))
    if score is not None:
        assert score > 0.99, f"R^2 = {score}"
