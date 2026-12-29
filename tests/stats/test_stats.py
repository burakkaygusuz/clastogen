import itertools
import math
from collections.abc import Callable
from statistics import NormalDist
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from clastogen.stats.assertions import (
    assert_pass_rate,
    compute_wilson_interval,
    drop_upper_bound,
    evaluate_pass_rate,
)
from clastogen.stats.regression import (
    assert_no_regression,
    compare_pass_counts,
    evaluate_regression,
)


def _counting(outcome: bool) -> tuple[Callable[[], bool], list[int]]:
    calls = [0]

    def evaluator() -> bool:
        calls[0] += 1
        return outcome

    return evaluator, calls


def test_wilson_interval_edges_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    for toward in (-math.inf, math.inf):
        z = math.nextafter(NormalDist().inv_cdf(0.975), toward)
        monkeypatch.setattr(NormalDist, "inv_cdf", lambda self, q, z=z: z)
        assert compute_wilson_interval(0, 10)[0] == 0.0
        assert compute_wilson_interval(10, 10)[1] == 1.0

    invalid = [
        ((0, 0), "Total trials must be at least 1"),
        ((5, 4), "Successes"),
        ((1, 2, 1.5), "Confidence must be strictly between 0 and 1"),
    ]
    for args, match in invalid:
        with pytest.raises(ValueError, match=match):
            compute_wilson_interval(*args)


@given(k=st.integers(min_value=0, max_value=100), n=st.integers(min_value=1, max_value=100))
def test_wilson_interval_hypothesis_property(k: int, n: int) -> None:
    k = min(k, n)
    low, high = compute_wilson_interval(k, n, confidence=0.95)
    assert 0.0 <= low <= high <= 1.0


def test_drop_upper_bound_matches_wilson_gap() -> None:
    for n, alpha in ((5, 0.05), (20, 0.05), (30, 0.05), (20, 0.1)):
        z2 = NormalDist().inv_cdf(1 - alpha) ** 2
        assert drop_upper_bound(n, n, n, alpha) == pytest.approx(z2 / (n + z2)), (n, alpha)


@given(st.integers(0, 20), st.integers(0, 20))
def test_drop_upper_bound_covers_the_observed_drop_and_grows_with_failures(base: int, cand: int) -> None:
    bound = drop_upper_bound(base, cand, 20)
    assert bound >= (base - cand) / 20 - 1e-12
    if cand > 0:
        assert drop_upper_bound(base, cand - 1, 20) >= bound


def test_pass_rate_evaluation_and_assertion() -> None:
    passing, pass_calls = _counting(True)
    res = evaluate_pass_rate(passing)
    assert res.passed
    assert res.decided
    assert pass_calls[0] == res.sample_count == res.success_count == 12
    assert res.observed_rate == 1.0

    failing, fail_calls = _counting(False)
    with pytest.raises(AssertionError) as exc_info:
        assert_pass_rate(failing, description="payment_authorization")
    assert fail_calls[0] == 3
    message = str(exc_info.value)
    assert "Statistical pass rate assertion failed: 'payment_authorization'" in message
    assert "Observed Rate   : 0.0%" in message
    assert "indifference zone down to 70.0%" in message

    trunc_pass, _ = _counting(True)
    flaky = itertools.cycle([True, True, False]).__next__
    good = evaluate_pass_rate(trunc_pass, max_samples=5)
    bad = evaluate_pass_rate(flaky, max_samples=4)
    assert (good.passed, good.decided, good.sample_count) == (True, False, 5)
    assert (bad.passed, bad.decided, bad.sample_count) == (False, False, 4)

    assert assert_pass_rate(lambda: True).passed


def test_pass_rate_rejects_invalid_arguments() -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        ({"min_rate": 1.1}, "min_rate"),
        ({"tolerance": 0.0}, "tolerance"),
        ({"confidence": 1.0}, "confidence"),
        ({"max_samples": 0}, "max_samples"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            evaluate_pass_rate(lambda: True, **kwargs)


def test_regression_evaluation_and_assertion() -> None:
    paired_ok = evaluate_regression(
        iter([True, False, True, True, True]).__next__,
        iter([False, True, True, True, True]).__next__,
        sample_count=5,
        paired=True,
    )
    assert paired_ok.test_name == "mcnemar"
    dropped = evaluate_regression(lambda: True, lambda: False, sample_count=10)
    assert (dropped.regressed, dropped.baseline_rate, dropped.candidate_rate) == (True, 1.0, 0.0)
    assert paired_ok.p_value == pytest.approx(0.75)
    assert not paired_ok.regressed

    paired_base = itertools.cycle([True, True, False, True, True, False, True, True]).__next__
    paired_cand = itertools.cycle([False, False, False, False, True, False, False, False]).__next__
    with pytest.raises(AssertionError) as paired_exc:
        assert_no_regression(
            paired_base,
            paired_cand,
            confidence=0.95,
            sample_count=20,
            paired=True,
            description="prompt_v2_regression",
        )
    assert "Significant performance regression detected: 'prompt_v2_regression'" in str(paired_exc.value)

    with pytest.raises(AssertionError) as fisher_exc:
        assert_no_regression(
            lambda: True,
            lambda: False,
            confidence=0.95,
            sample_count=10,
            paired=False,
            description="independent_trial",
        )
    assert "Significant performance regression detected: 'independent_trial'" in str(fisher_exc.value)
    assert "fisher_exact" in str(fisher_exc.value)

    assert not assert_no_regression(lambda: True, lambda: True, sample_count=5, paired=False).regressed

    worse = evaluate_regression(
        lambda: True, itertools.cycle([False, False, False, True]).__next__, sample_count=40, paired=False
    )
    assert worse.regressed
    assert worse.p_value < 0.001
    better = evaluate_regression(
        itertools.cycle([False, False, False, True]).__next__, lambda: True, sample_count=40, paired=False
    )
    assert not better.regressed
    assert better.p_value == pytest.approx(1.0)


def test_regression_rejects_invalid_and_underpowered_arguments() -> None:
    eval_cases: list[tuple[dict[str, Any], str]] = [
        ({"sample_count": 4}, "sample_count"),
        ({"confidence": 0.5}, "confidence"),
        ({"confidence": 1.0}, "confidence"),
    ]
    for kwargs, match in eval_cases:
        with pytest.raises(ValueError, match=match):
            evaluate_regression(lambda: True, lambda: True, **kwargs)

    for sample_count, confidence, match in ((4, 0.95, "sample_count"), (10, 0.5, "confidence")):
        with pytest.raises(ValueError, match=match):
            compare_pass_counts(3, 3, sample_count, confidence)

    for baseline, candidate in ((12, 0), (5, 11), (-1, 3), (3, -1)):
        with pytest.raises(ValueError, match="must be between 0 and sample_count"):
            compare_pass_counts(baseline, candidate, 10)

    for sample_count, confidence, paired in ((5, 0.999, False), (5, 0.99, True), (6, 0.99, True)):
        with pytest.raises(ValueError, match="cannot show a regression"):
            evaluate_regression(lambda: True, lambda: False, confidence, sample_count, paired)

    assert compare_pass_counts(5, 0, 5, confidence=0.99).regressed
    assert evaluate_regression(lambda: True, lambda: False, 0.99, sample_count=7, paired=True).regressed

    def one() -> int:
        return 1

    not_bool: Any = one

    for paired in (False, True):
        with pytest.raises(TypeError, match="bool"):
            evaluate_regression(not_bool, lambda: True, sample_count=5, paired=paired)


@given(
    sample_count=st.integers(min_value=5, max_value=40),
    baseline=st.data(),
    confidence=st.floats(min_value=0.6, max_value=0.99),
)
def test_compare_pass_counts_matches_the_unpaired_evaluation(
    sample_count: int, baseline: st.DataObject, confidence: float
) -> None:
    b = baseline.draw(st.lists(st.booleans(), min_size=sample_count, max_size=sample_count))
    c = baseline.draw(st.lists(st.booleans(), min_size=sample_count, max_size=sample_count))

    expected = evaluate_regression(
        iter(b).__next__, iter(c).__next__, confidence=confidence, sample_count=sample_count, paired=False
    )
    assert compare_pass_counts(sum(b), sum(c), sample_count, confidence) == expected
