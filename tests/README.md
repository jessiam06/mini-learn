# Test suite

Fits every model on synthetic data where the right answer is known, and reports where the result is wrong.
A failing test means a problem in `models.py` or `metrics.py`, so red is expected until those bugs are fixed.

## Setup (once)

In VS Code, open the project folder, then **Terminal > New Terminal**:

```
python -m pip install numpy pytest
```

`python -m pip` runs pip (Python's package installer) for the same Python that will run the tests.
`install` downloads the packages named after it. If Windows can't find `python`, use `py` instead.

## Running

Run these from the project folder, the one that contains `models.py`.

| Command | What it does |
|---|---|
| `python -m pytest` | Runs every test. `-m pytest` means "run the installed module called pytest". |
| `python -m pytest tests/test_kmeans.py` | Runs one file. |
| `python -m pytest -k entropy` | `-k` (keyword) runs only the tests whose name contains that word. |
| `python -m pytest -x` | `-x` (exit) stops at the first failure. |
| `python -m pytest --lf` | `--lf` (last failed) re-runs only the tests that failed last time. |
| `python -m pytest -m "not edge"` | `-m` after `pytest` means "marker". This skips the awkward-input tests. |

## Reading the output

- Each `.` is a pass and each `F` is a failure.
- Every failure gets its own section. Lines starting with `E` say what went wrong.
- The scoreboard near the end counts passes and failures per file.
- To see what a test expects, open it and read its docstring.

A good way to work: pick one failing test, run only that one with `-k`, fix the model, and repeat until it passes.
Then run everything, to check that nothing else broke.

## Files

- `synthetic.py` makes the datasets.
- `helpers.py` has checks shared between files, such as comparing two clusterings.
- `conftest.py` is loaded by pytest automatically. It fixes the random seed and prints the scoreboard.
- `test_common_interface.py` checks what every model shares. The other `test_*.py` files cover one model each, or the metrics.

Tests marked `edge` use awkward but realistic input, such as duplicated columns or labels with shape `(n,)`.
A model passes these either by working or by raising its own clear error.
