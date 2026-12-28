"""Small checks shared by several test files."""
import traceback
from pathlib import Path

import numpy as np

LIBRARY_FOLDER = Path(__file__).resolve().parent.parent


def same_grouping(labels_a, labels_b):
    """
    True if two labellings split the points into the same groups.

    Cluster numbers are arbitrary: [0,0,1] and [5,5,2] describe the same clustering,
    so clusterings can't be compared with ==. Instead, compare which PAIRS share a label.
    """
    a, b = np.ravel(labels_a), np.ravel(labels_b)
    return np.array_equal(a[:, None] == a, b[:, None] == b)


def cluster_labels(model, X):
    """One label per point, whether predict() returns labels (n,1) or probabilities (n,k)."""
    out = np.asarray(model.predict(X))
    if out.ndim == 2 and out.shape[1] > 1:
        return np.argmax(out, axis=1)
    return out.ravel()


def run_or_explain(action):
    """
    Runs action(). Awkward input may be handled in two acceptable ways:
      1. it works: the result is returned, and the test checks it
      2. the library itself notices and raises an error: None is returned

    An error that escapes from inside numpy or plain Python is not acceptable,
    because it tells the user nothing about what was wrong with their data.
    """
    try:
        return action()
    except Exception as error:
        last = traceback.extract_tb(error.__traceback__)[-1]
        deliberate = (last.line or "").startswith("raise") and LIBRARY_FOLDER in Path(last.filename).resolve().parents
        if deliberate:
            return None
        raise AssertionError(
            f"Crashed at {Path(last.filename).name}:{last.lineno} with an accidental error, "
            f"not one the library raised on purpose.\n{type(error).__name__}: {error}"
        ) from error
