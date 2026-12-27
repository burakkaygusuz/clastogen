import inspect
import logging
import math
from collections.abc import Callable, Sequence
from functools import cache

from clastogen.stats.types import Decision, SPRTConfig, SPRTResult

logger = logging.getLogger(__name__)

MAX_FIXED_N = 2000


def check_outcome(raw: object) -> bool:
    """Returns raw if it is a bool; rejects awaitables and other types with TypeError."""
    if inspect.isawaitable(raw):
        raise TypeError("evaluator returned an awaitable/coroutine; expected synchronous callable returning bool")
    if not isinstance(raw, bool):
        raise TypeError(f"evaluator must return bool, got {type(raw).__name__}")
    return raw


def estimate_p0(outcomes: Sequence[bool]) -> float:
    """Estimates the baseline pass probability with Laplace's rule of succession, (s + 1) / (n + 2)."""
    return (sum(outcomes) + 1) / (len(outcomes) + 2)


def _pmf(n: int, k: int, p: float) -> float:
    """P(X = k) for X ~ Binomial(n, p), computed in log space so large n cannot overflow."""
    log_comb = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log_comb + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_cdf(n: int, c: int, p: float) -> float:
    """P(X <= c) for X ~ Binomial(n, p)."""
    return sum(_pmf(n, k, p) for k in range(c + 1))


@cache
def fixed_sample_size(config: SPRTConfig) -> tuple[int, int] | None:
    """Smallest (n, c) of a one-sided binomial test with the SPRT's error rates: KILLED if passes <= c.

    Track the lowest cutoff satisfying beta. Adding one Bernoulli trial raises it by at most one.
    At a fixed cutoff c, the CDF loses p * P(X_n=c). Raising c instead gains (1-p) * P(X_n=c+1).
    Use relaxed bounds for this screen, then verify potential solutions with the original log-space sums.
    """
    guard = 1e-8  # Allow for accumulated roundoff over at most MAX_FIXED_N steps.
    c = 0
    f0 = f1 = 1.0
    for n in range(MAX_FIXED_N):
        loss0 = config.p0 * _pmf(n, c, config.p0)
        loss1 = config.p1 * _pmf(n, c, config.p1)
        if 1 - (f1 - loss1) > config.beta + guard:
            ratio = (n - c) / (c + 1)
            f0 += ratio * loss0
            f1 += ratio * loss1
            c += 1
        else:
            f0 -= loss0
            f1 -= loss1
        if f0 > config.alpha + guard:
            continue

        alpha = power = 0.0
        for cutoff in range(n + 1):
            alpha += _pmf(n + 1, cutoff, config.p0)
            if alpha > config.alpha:
                break
            power += _pmf(n + 1, cutoff, config.p1)
            if 1 - power <= config.beta:
                return n + 1, cutoff
    return None


class SPRT:
    """Wald's Sequential Probability Ratio Test engine for Bernoulli trials with early stopping."""

    def __init__(self, config: SPRTConfig) -> None:
        self.config = config
        self.threshold_a = math.log1p(-config.beta) - math.log(config.alpha)
        self.threshold_b = math.log(config.beta / (1.0 - config.alpha))
        self.llr_pass = math.log(config.p1 / config.p0)
        self.llr_fail = math.log((1.0 - config.p1) / (1.0 - config.p0))

    def run_evaluator(self, evaluator: Callable[[], bool]) -> SPRTResult:
        """Executes evaluator dynamically until a decision is reached or max_steps is exhausted."""
        cumulative_llr = 0.0
        passes = 0
        step = 0
        while step < self.config.max_steps:
            step += 1
            outcome = check_outcome(evaluator())
            passes += outcome
            cumulative_llr += self.llr_pass if outcome else self.llr_fail
            if cumulative_llr >= self.threshold_a:
                decision = Decision.KILLED
                break
            if cumulative_llr <= self.threshold_b:
                decision = Decision.SURVIVED
                break
        else:
            decision = Decision.INCONCLUSIVE

        logger.debug("SPRT %s after %d step(s) (LLR=%.3f)", decision.value, step, cumulative_llr)
        return SPRTResult(decision=decision, sample_count=step, cumulative_llr=cumulative_llr, passes=passes)
