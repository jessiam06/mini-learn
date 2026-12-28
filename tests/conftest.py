"""pytest loads this file automatically. It holds setup shared by every test file."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def fixed_seed():
    """Runs before every test, so models that use np.random behave the same on each run."""
    np.random.seed(0)


def pytest_terminal_summary(terminalreporter):
    """Prints a scoreboard with one row per test file at the end of the run."""
    passed, failed = Counter(), Counter()
    for outcome, counter in (("passed", passed), ("failed", failed), ("error", failed)):
        for report in terminalreporter.stats.get(outcome, []):
            counter[Path(report.nodeid.split("::")[0]).stem] += 1

    files = sorted(set(passed) | set(failed))
    if not files:
        return
    terminalreporter.section("scoreboard")
    terminalreporter.write_line(f"{'file':<28}{'passed':>8}{'failed':>8}")
    for name in files:
        terminalreporter.write_line(f"{name:<28}{passed[name]:>8}{failed[name]:>8}")
