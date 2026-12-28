"""
Synthetic datasets for the test suite.

Each function takes a seed, so the "random" data is identical on every run.
Shapes follow the library's convention: X is (n,d) and y is (n,1).
"""
import numpy as np


def linear_data(n=200, weights=(3.0, -2.0), bias=5.0, noise=0.1, seed=0):
    """y = X @ weights + bias + noise. The true weights and bias are known, so a fit can be checked against them."""
    rng = np.random.default_rng(seed)
    w = np.array(weights).reshape(-1, 1)
    X = rng.standard_normal((n, len(w)))
    y = X @ w + bias + noise * rng.standard_normal((n, 1))
    return X, y


def blobs(centres=((0, 0), (8, 0), (0, 8)), n_per_blob=50, spread=0.3, seed=0):
    """Round clouds of points, one per centre. Row order is shuffled. y is the index of the centre."""
    rng = np.random.default_rng(seed)
    centres = np.array(centres, dtype=float)
    y = np.repeat(np.arange(len(centres)), n_per_blob)
    X = centres[y] + spread * rng.standard_normal((len(y), centres.shape[1]))
    order = rng.permutation(len(y))
    return X[order], y[order].reshape(-1, 1)


def rings(n_per_ring=80, radii=(1.0, 4.0), seed=0):
    """Evenly spaced points on circles sharing a centre. No straight line or centroid can separate them."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, n_per_ring, endpoint=False)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    X = np.vstack([r * circle for r in radii])
    y = np.repeat(np.arange(len(radii)), n_per_ring)
    order = rng.permutation(len(y))
    return X[order], y[order].reshape(-1, 1)


def staircase(n=300, seed=0):
    """Three classes, decided by which third of [0,3) feature 0 is in. Feature 1 is pure noise."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 3, size=(n, 2))
    return X, np.floor(X[:, [0]]).astype(int)
