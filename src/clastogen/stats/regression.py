from __future__ import annotations

import math
from collections.abc import Callable

from clastogen.stats.sprt import check_outcome
from clastogen.stats.types import RegressionResult


def _binom_upper_tail(wins: int, n: int) -> float:
    """Exact P(X >= wins) for X ~ Binomial(n, 0.5)."""
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / (1 << n)


def _fisher_upper_tail(a: int, c: int, n: int) -> float:
    """Exact one-sided Fisher p-value P(X >= a) for two groups of n with a and c passes (fixed margins)."""
    total_passes = a + c
    return sum(
        math.comb(n, x) * math.comb(n, total_passes - x) for x in range(a, min(n, total_passes) + 1)
    ) / math.comb(2 * n, total_passes)


def fisher_min_p_value(n: int) -> float:
    """The smallest one-sided Fisher p-value two groups of n trials can give: n of n passes against none."""
    return 1 / math.comb(2 * n, n)


def _check_regression_args(sample_count: int, confidence: float, paired: bool) -> None:
    if sample_count < 5:
        raise ValueError(f"sample_count must be >= 5, got {sample_count}")
    if not (0.5 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0.5, 1), got {confidence}")
    min_p = 0.5**sample_count if paired else fisher_min_p_value(sample_count)
    if min_p >= 1.0 - confidence:
        raise ValueError(
            f"sample_count={sample_count} cannot show a regression at confidence={confidence}: the smallest possible "
            f"p-value is {min_p:.4g}; raise sample_count or lower confidence"
        )


def compare_pass_counts(
    baseline_passes: int,
    candidate_passes: int,
    sample_count: int,
    confidence: float = 0.95,
    description: str | None = None,
) -> RegressionResult:
    """Tests, one-sided with Fisher's exact test, whether the candidate's pass count is lower than the baseline's.

    Both counts come from sample_count independent trials; use it when the outcomes are already recorded.
    """
    _check_regression_args(sample_count, confidence, paired=False)
    for name, passes in (("baseline_passes", baseline_passes), ("candidate_passes", candidate_passes)):
        if not 0 <= passes <= sample_count:
            raise ValueError(f"{name} must be between 0 and sample_count ({sample_count}), got {passes}")
    p_val = _fisher_upper_tail(baseline_passes, candidate_passes, sample_count)
    return RegressionResult(
        regressed=p_val < 1.0 - confidence,
        p_value=p_val,
        test_name="fisher_exact",
        baseline_rate=baseline_passes / sample_count,
        candidate_rate=candidate_passes / sample_count,
        sample_count=sample_count,
        description=description,
    )


def evaluate_regression(
    baseline_fn: Callable[[], bool],
    candidate_fn: Callable[[], bool],
    confidence: float = 0.95,
    sample_count: int = 30,
    paired: bool = True,
    description: str | None = None,
) -> RegressionResult:
    """Tests, one-sided, whether candidate_fn has a lower pass rate than baseline_fn.

    Paired mode runs both callables once per trial and applies a one-sided exact McNemar test to the discordant
    pairs; it is only valid when both callables evaluate the same input within a trial (e.g. the same prompt,
    case or seed). Unpaired mode applies a one-sided Fisher exact test to the two pass/fail tables.
    """
    _check_regression_args(sample_count, confidence, paired)

    if not paired:
        return compare_pass_counts(
            sum(check_outcome(baseline_fn()) for _ in range(sample_count)),
            sum(check_outcome(candidate_fn()) for _ in range(sample_count)),
            sample_count,
            confidence,
            description,
        )

    pairs = [(check_outcome(baseline_fn()), check_outcome(candidate_fn())) for _ in range(sample_count)]
    b_passes = sum(b for b, _ in pairs)
    c_passes = sum(c for _, c in pairs)
    b_wins = sum(b and not c for b, c in pairs)
    discordant = b_wins + sum(c and not b for b, c in pairs)
    p_val = _binom_upper_tail(b_wins, discordant) if discordant else 1.0

    return RegressionResult(
        regressed=p_val < 1.0 - confidence,
        p_value=p_val,
        test_name="mcnemar",
        baseline_rate=b_passes / sample_count,
        candidate_rate=c_passes / sample_count,
        sample_count=sample_count,
        description=description,
    )


def assert_no_regression(
    baseline_fn: Callable[[], bool],
    candidate_fn: Callable[[], bool],
    confidence: float = 0.95,
    sample_count: int = 30,
    paired: bool = True,
    description: str | None = None,
) -> RegressionResult:
    """Asserts that candidate_fn does not have a significantly lower pass rate than baseline_fn.

    Raises AssertionError if the one-sided regression test is significant at the given confidence.
    Improvements and statistically insignificant drops pass.
    """
    res = evaluate_regression(
        baseline_fn=baseline_fn,
        candidate_fn=candidate_fn,
        confidence=confidence,
        sample_count=sample_count,
        paired=paired,
        description=description,
    )

    if res.regressed:
        desc_str = f": '{res.description}'" if bool(res.description) else ""
        msg = (
            f"Significant performance regression detected{desc_str}\n"
            f"  Baseline Rate   : {res.baseline_rate * 100:.1f}%\n"
            f"  Candidate Rate  : {res.candidate_rate * 100:.1f}%\n"
            f"  Test Method     : {res.test_name}\n"
            f"  P-Value         : p = {res.p_value:.4f} (< alpha={1.0 - confidence:.4f})\n"
            f"  Sample Count    : {res.sample_count}"
        )
        raise AssertionError(msg)

    return res
