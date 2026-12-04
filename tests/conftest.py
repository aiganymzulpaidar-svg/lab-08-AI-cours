import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def shoplearn():
    """Run ``python -m shoplearn`` as a user would, from the repository root."""

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "shoplearn", *map(str, args)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )

    return run
