"""Runs every check of the CI test job at the same time and prints the output of those that fail.

Usage: uv run python scripts/check.py
"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHECKS = (
    "ruff check .",
    "ruff format --check .",
    "ty check --error-on-warning",
    "coverage run -m pytest -q -n auto --maxprocesses 6",
    "pytest --clastogen -n 2 --pyargs clastogen.demo",
    "pytest --clastogen -n 2 examples/",
)
COVERAGE = ("coverage combine -q", "coverage report --skip-covered")


def passes(command: str) -> bool:
    start = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-m", *command.split()],
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    failed = result.returncode != 0
    line = f"{'FAIL' if failed else 'ok':<4} {time.monotonic() - start:5.1f}s  {command}\n"
    sys.stdout.buffer.write(line.encode() + (result.stdout if failed else b""))
    sys.stdout.buffer.flush()
    return not failed


if __name__ == "__main__":
    passes("coverage erase")  # data left by an interrupted run would count as covered
    with ThreadPoolExecutor() as pool:
        checked = list(pool.map(passes, CHECKS))
    sys.exit(not all([*checked, *map(passes, COVERAGE)]))
