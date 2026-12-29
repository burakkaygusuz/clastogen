import math
import subprocess
import sys
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pytest_check import check

from clastogen import SPRT, Decision, SPRTConfig
from clastogen.core.config import ClastogenParams
from clastogen.core.models import MIN_BASELINE_P0
from clastogen.stats import sprt as sprt_module
from clastogen.stats.assertions import evaluate_pass_rate
from clastogen.stats.regression import evaluate_regression
from clastogen.stats.sprt import binom_cdf, check_outcome, fixed_sample_size

CONFIG = SPRTConfig(alpha=0.05, beta=0.10, p0=0.90, p1=0.60, max_steps=20)


def test_wald_thresholds_and_decision_paths() -> None:
    engine = SPRT(CONFIG)
    check.almost_equal(engine.threshold_a, math.log(0.90 / 0.05))
    check.almost_equal(engine.threshold_b, math.log(0.10 / 0.95))
    check.almost_equal(engine.llr_pass, math.log(2.0 / 3.0))
    check.almost_equal(engine.llr_fail, math.log(4.0))

    killed = engine.run_evaluator(iter([False, False, False]).__next__)
    check.equal(killed.decision, Decision.KILLED)
    check.equal(killed.sample_count, 3)
    check.equal(killed.passes, 0)
    check.greater_equal(killed.cumulative_llr, engine.threshold_a)

    survived = engine.run_evaluator(iter([True] * 10).__next__)
    check.equal(survived.decision, Decision.SURVIVED)
    check.equal(survived.sample_count, 6)
    check.less_equal(survived.cumulative_llr, engine.threshold_b)

    truncated = SPRT(replace(CONFIG, max_steps=6)).run_evaluator(iter([False, True, True, True, False, True]).__next__)
    assert (truncated.decision, truncated.sample_count) == (Decision.INCONCLUSIVE, 6)

    extreme = SPRTConfig(alpha=math.nextafter(0, 1), p0=math.nextafter(1, 0), p1=0.1, max_steps=25)
    overflow_kill = SPRT(extreme).run_evaluator(iter([False] * 21).__next__)
    assert (overflow_kill.decision, overflow_kill.sample_count) == (Decision.KILLED, 21)


def test_check_outcome_rejects_awaitables_and_non_bools() -> None:
    async def async_eval() -> bool:
        return True

    coro = async_eval()
    try:
        with pytest.raises(TypeError, match="awaitable/coroutine"):
            check_outcome(coro)
    finally:
        coro.close()

    for bad in (1, "true", None):
        with pytest.raises(TypeError, match="must return bool"):
            check_outcome(bad)
    assert check_outcome(True) is True
    assert check_outcome(False) is False


def test_sprt_config_validation() -> None:
    for p0, delta in ((1.0, 0.25), (0.5, 0.6)):
        with pytest.raises(ValueError, match="0 < p1 < p0 < 1"):
            SPRTConfig.from_absolute_drop(p0=p0, delta=delta)
    bad_alphas: list[Any] = [0.0, 1.0, True, "0.05"]
    for bad_alpha in bad_alphas:
        with pytest.raises(ValueError, match="alpha must be a number"):
            SPRTConfig(alpha=bad_alpha)
    with pytest.raises(ValueError, match="alpha \\+ beta must be < 1"):
        SPRTConfig(alpha=0.6, beta=0.4)
    for bad_steps in (0, -1, True):
        with pytest.raises(ValueError, match="max_steps must be an integer >= 1"):
            SPRTConfig(max_steps=bad_steps)


def test_fixed_sample_size_matches_exact_minimum() -> None:
    cases = [
        (SPRTConfig(alpha=0.05, beta=0.10, p0=0.90, p1=0.60), (18, 13)),
        (SPRTConfig(alpha=0.05, beta=0.10, p0=0.75, p1=0.50), (33, 20)),
        # Exercises exact alpha break after relaxed screen and loop exhaustion before returning.
        (SPRTConfig(alpha=0.05, beta=0.05, p0=0.95, p1=0.05), (3, 1)),
        (SPRTConfig(alpha=0.10, beta=0.05, p0=0.95, p1=0.05), (2, 1)),
    ]
    for config, expected in cases:
        found = fixed_sample_size(config)
        assert found is not None, config
        n, c = found
        check.equal((n, c), expected)
        check.less_equal(binom_cdf(n, c, config.p0), config.alpha)
        check.less_equal(1 - binom_cdf(n, c, config.p1), config.beta)
        check.is_false(
            any(
                binom_cdf(n - 1, k, config.p0) <= config.alpha and 1 - binom_cdf(n - 1, k, config.p1) <= config.beta
                for k in range(n - 1)
            )
        )


def test_fixed_sample_size_small_delta_and_cap() -> None:
    small_delta = SPRTConfig.from_absolute_drop(p0=11 / 12, delta=0.02, alpha=0.05, beta=0.10, max_steps=20)
    found = fixed_sample_size(small_delta)
    assert found is not None
    n, c = found
    assert n > 1030
    assert binom_cdf(n, c, small_delta.p0) <= small_delta.alpha
    assert 1 - binom_cdf(n, c, small_delta.p1) <= small_delta.beta
    assert binom_cdf(n, c - 1, small_delta.p0) <= small_delta.alpha
    assert 1 - binom_cdf(n, c - 1, small_delta.p1) > small_delta.beta

    beyond_cap = SPRTConfig.from_absolute_drop(p0=11 / 12, delta=0.01, alpha=0.05, beta=0.10, max_steps=20)
    assert fixed_sample_size(beyond_cap) is None


@given(st.integers(2, 99), st.integers(1, 98), st.integers(1, 49), st.integers(1, 49))
def test_first_feasible_cutoff_matches_exhaustive_search(high: int, gap: int, a: int, b: int) -> None:
    config = SPRTConfig(p0=high / 100, p1=max(1, high - gap) / 100, alpha=a / 101, beta=b / 101)

    def mass(n: int, k: int, p: float) -> float:
        return float(math.comb(n, k) * p**k * (1 - p) ** (n - k))

    with patch.object(sprt_module, "MAX_FIXED_N", 40):
        found = fixed_sample_size.__wrapped__(config)
    for n in range(1, 41):
        alpha = power = 0.0
        for k in range(n):
            alpha += mass(n, k, config.p0)
            power += mass(n, k, config.p1)
            if alpha <= config.alpha and 1 - power <= config.beta:
                assert found == (n, k)
                return
    assert found is None


@settings(max_examples=12)
@given(st.floats(0.020, 0.024))
def test_small_drops_have_finite_error_rates(delta: float) -> None:
    config = SPRTConfig.from_absolute_drop(11 / 12, delta)
    found = fixed_sample_size(config)
    assert found is not None
    n, c = found
    assert 0 <= binom_cdf(n, c, config.p0) <= config.alpha
    assert 0 <= 1 - binom_cdf(n, c, config.p1) <= config.beta


@given(st.floats(MIN_BASELINE_P0, 1), st.floats(0.01, 0.99))
def test_invalid_hypotheses_are_rejected_before_sampling(delta: float, p: float) -> None:
    with pytest.raises(ValueError, match="delta"):
        ClastogenParams("agent:PROMPT", delta=delta)
    for p0, drop in [(p, p), (1.0, p)]:
        with pytest.raises(ValueError, match="p1"):
            SPRTConfig.from_absolute_drop(p0, drop)
    with pytest.raises(ValueError, match="min_rate"):
        evaluate_pass_rate(lambda: pytest.fail("sampled"), min_rate=1, tolerance=p)


@given(st.integers(5, 12))
def test_underpowered_probes_and_comparisons_reject_before_sampling(n: int) -> None:
    alpha = 0.5 / math.comb(2 * n, n)
    with pytest.raises(ValueError, match="too few"):
        ClastogenParams("agent:PROMPT", oracle_samples=n, alpha=alpha)
    with pytest.raises(ValueError, match="sample_count"):
        evaluate_regression(lambda: pytest.fail("sampled"), lambda: False, sample_count=n, confidence=1 - alpha)


def test_importing_the_stats_does_not_load_pytest() -> None:
    code = "import sys, clastogen.stats.sprt; assert 'pytest' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
