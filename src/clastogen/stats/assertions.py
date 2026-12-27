from __future__ import annotations

import math
from collections.abc import Callable
from statistics import NormalDist

from clastogen.stats.sprt import SPRT
from clastogen.stats.types import Decision, PassRateResult, SPRTConfig


def compute_wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Computes the Wilson score confidence interval for a binomial proportion.

    Args:
        successes: Number of successful Bernoulli trials (0 <= successes <= total).
        total: Total number of trials (total >= 1).
        confidence: Desired two-sided confidence level (0.0 < confidence < 1.0).

    Returns:
        A tuple of (lower_bound, upper_bound) strictly clamped within [0.0, 1.0].
    """
    if total < 1:
        raise ValueError(f"Total trials must be at least 1, got {total}")
    if not (0 <= successes <= total):
        raise ValueError(f"Successes ({successes}) must be between 0 and total ({total})")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"Confidence must be strictly between 0 and 1, got {confidence}")

    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == total else min(1.0, centre + half)
    return low, high


def drop_upper_bound(baseline_passes: int, candidate_passes: int, n: int, alpha: float = 0.05) -> float:
    """Computes the one-sided (1 - alpha) upper bound of the pass rate drop between two groups of n trials.

    This is Newcombe's hybrid score bound, built from two Wilson intervals at confidence 1 - 2 * alpha. It is an
    approximation, fine from about 20 trials per group. alpha must be < 0.5.
    """
    high_b = compute_wilson_interval(baseline_passes, n, 1 - 2 * alpha)[1]
    low_c = compute_wilson_interval(candidate_passes, n, 1 - 2 * alpha)[0]
    p_b, p_c = baseline_passes / n, candidate_passes / n
    return p_b - p_c + math.hypot(high_b - p_b, p_c - low_c)


def _validate_pass_rate_inputs(min_rate: float, tolerance: float, confidence: float, max_samples: int) -> None:
    if not (0.0 < min_rate < 1.0):
        raise ValueError(f"min_rate must be in (0, 1), got {min_rate}")
    if not (0.0 < tolerance < 1.0):
        raise ValueError(f"tolerance must be in (0, 1), got {tolerance}")
    if not (0.5 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0.5, 1), got {confidence}")
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples}")


def evaluate_pass_rate(
    evaluator: Callable[[], bool],
    min_rate: float = 0.90,
    tolerance: float = 0.20,
    confidence: float = 0.95,
    max_samples: int = 50,
    description: str | None = None,
) -> PassRateResult:
    """Decides with Wald's SPRT whether evaluator meets min_rate, sampling until a decision or max_samples.

    The test is H0: rate = min_rate against H1: rate = min_rate - tolerance, with both error rates set to
    1 - confidence: a true rate of min_rate or higher passes with probability >= confidence, and a true rate of
    min_rate - tolerance or lower fails with probability >= confidence. Rates in between form the indifference
    zone where either outcome is acceptable. If max_samples runs out first, the sign of the log-likelihood ratio
    decides, which keeps both error rates close to nominal when max_samples is large enough (see docs/statistics.md).

    Args:
        evaluator: Zero-argument callable returning True (pass) or False (fail).
        min_rate: Pass probability that must be accepted, in (0.0, 1.0).
        tolerance: Width of the indifference zone below min_rate, in (0.0, 1.0).
        confidence: Probability of the correct decision at both ends of the indifference zone, in (0.5, 1.0).
        max_samples: Maximum number of evaluator calls.
        description: Optional label for diagnostics.
    """
    _validate_pass_rate_inputs(min_rate, tolerance, confidence, max_samples)
    error_rate = 1.0 - confidence
    sprt = SPRT(
        SPRTConfig.from_absolute_drop(
            p0=min_rate, delta=tolerance, alpha=error_rate, beta=error_rate, max_steps=max_samples
        )
    )

    res = sprt.run_evaluator(evaluator)
    passed = res.decision == Decision.SURVIVED or (res.decision == Decision.INCONCLUSIVE and res.cumulative_llr < 0.0)

    ci_low, ci_high = compute_wilson_interval(res.passes, res.sample_count, confidence)
    return PassRateResult(
        passed=passed,
        observed_rate=res.passes / res.sample_count,
        sample_count=res.sample_count,
        success_count=res.passes,
        ci_lower=ci_low,
        ci_upper=ci_high,
        confidence=confidence,
        decided=res.decision != Decision.INCONCLUSIVE,
        description=description,
    )


def assert_pass_rate(
    evaluator: Callable[[], bool],
    min_rate: float = 0.90,
    tolerance: float = 0.20,
    confidence: float = 0.95,
    max_samples: int = 50,
    description: str | None = None,
) -> PassRateResult:
    """Asserts evaluate_pass_rate's decision; raises AssertionError with statistical diagnostics on failure."""
    res = evaluate_pass_rate(
        evaluator=evaluator,
        min_rate=min_rate,
        tolerance=tolerance,
        confidence=confidence,
        max_samples=max_samples,
        description=description,
    )

    if not res.passed:
        desc_str = f": '{res.description}'" if bool(res.description) else ""
        msg = (
            f"Statistical pass rate assertion failed{desc_str}\n"
            f"  Observed Rate   : {res.observed_rate * 100:.1f}% ({res.success_count} passes / {res.sample_count} samples)\n"
            f"  Required Min    : {min_rate * 100:.1f}% (indifference zone down to {(min_rate - tolerance) * 100:.1f}%)\n"
            f"  Wilson {res.confidence * 100:.0f}% CI   : [{res.ci_lower * 100:.1f}%, {res.ci_upper * 100:.1f}%] (not adjusted for early stopping)\n"
            f"  SPRT Decided    : {res.decided}"
        )
        raise AssertionError(msg)

    return res
