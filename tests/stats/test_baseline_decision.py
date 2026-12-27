from __future__ import annotations

import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from clastogen.core.config import ClastogenParams
from clastogen.core.models import BASELINE_RUNS, MIN_BASELINE_P0
from clastogen.execution.checks import config_from_baseline
from clastogen.stats.sprt import SPRT
from clastogen.stats.types import Decision

REPS = 2000


def _pct_killed(baseline_p: float, mutant_p: float, seed: int = 7) -> float:
    """Drives the baseline -> config_from_baseline -> SPRT decision path against accepted baselines only."""
    rng = random.Random(seed)  # noqa: S311
    killed = accepted = 0
    for _ in range(REPS):
        baseline = [True] + [rng.random() < baseline_p for _ in range(BASELINE_RUNS - 1)]
        config = config_from_baseline(baseline, delta=0.30, max_steps=20)
        if config is None:
            continue
        accepted += 1
        result = SPRT(config).run_evaluator(lambda: rng.random() < mutant_p)
        killed += result.decision is Decision.KILLED
    return killed / accepted * 100.0


def test_flaky_and_stable_baselines() -> None:
    assert config_from_baseline([True] * 7 + [False] * 3, delta=0.30, max_steps=20) is None

    config = config_from_baseline([True] * 10, delta=0.30, max_steps=15, alpha=0.01, beta=0.02)
    assert config is not None
    assert config.p0 == pytest.approx(11 / 12)
    assert config.p1 == pytest.approx(11 / 12 - 0.30)
    assert (config.max_steps, config.alpha, config.beta) == (15, 0.01, 0.02)


@given(
    delta=st.floats(min_value=0.01, max_value=MIN_BASELINE_P0, exclude_max=True),
    successes=st.integers(min_value=8, max_value=BASELINE_RUNS - 1),
)
def test_any_accepted_baseline_supports_a_valid_delta(delta: float, successes: int) -> None:
    ClastogenParams(target="app:P", delta=delta)
    baseline = [True] * successes + [False] * (BASELINE_RUNS - successes)

    assert config_from_baseline(baseline, delta=delta, max_steps=20) is not None


def test_delta_limits_and_probe_delta() -> None:
    for delta in (MIN_BASELINE_P0, 0.95):
        with pytest.raises(ValueError, match="lowest p0 an accepted baseline can measure"):
            ClastogenParams(target="app:P", delta=delta)

    assert ClastogenParams(target="app:P", delta=0.8, oracle_samples=10).delta == 0.8


def test_unchanged_mutant_is_rarely_falsely_killed() -> None:
    for true_p in (0.90, 0.95):
        assert _pct_killed(true_p, true_p) < 5.0, f"true_p={true_p}"


def test_strong_mutant_is_detected() -> None:
    assert _pct_killed(0.95, 0.30) > 95.0
