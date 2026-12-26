from __future__ import annotations

import random
import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from simulate_sprt_report import (
    FAMILY_SIZE,
    TEST_COUNTS,
    SimulationStats,
    format_fixed_n_report,
    format_full_flow_report,
    print_simulation_report,
)

from clastogen import SPRT, Decision, SPRTConfig
from clastogen.core.models import BASELINE_RUNS
from clastogen.execution.checks import config_from_baseline
from clastogen.stats.assertions import evaluate_pass_rate
from clastogen.stats.sprt import binom_cdf

FLOW_BASELINES = (0.70, 0.80, 0.90, 0.95, 0.99)
FIXED_SIZES = (10, 20, 30, 50, 100)


def _tally(
    decisions: list[Decision], steps: list[int], true_p: float, rejected: float, any_killed: float = 0.0
) -> SimulationStats:
    n = len(decisions)
    return SimulationStats(
        true_p=true_p,
        trials=n,
        pct_killed=decisions.count(Decision.KILLED) / n * 100.0,
        pct_survived=decisions.count(Decision.SURVIVED) / n * 100.0,
        pct_inconclusive=decisions.count(Decision.INCONCLUSIVE) / n * 100.0,
        asn=sum(steps) / n,
        min_steps=min(steps),
        max_steps=max(steps),
        pct_rejected=rejected,
        pct_any_killed=any_killed,
    )


def run_simulation(
    config: SPRTConfig,
    true_p: float,
    trials: int = 10_000,
    seed: int = 42,
) -> SimulationStats:
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be an integer >= 1")
    if not 0.0 <= true_p <= 1.0:
        raise ValueError("true_p must be in [0, 1]")

    rng = random.Random(seed)
    sprt = SPRT(config)

    def evaluator() -> bool:
        return rng.random() < true_p  # NOSONAR

    results = [sprt.run_evaluator(evaluator) for _ in range(trials)]
    return _tally([r.decision for r in results], [r.sample_count for r in results], true_p, 0.0)


def _baseline_config(
    rng: random.Random, baseline_p: float, delta: float, max_steps: int, alpha: float = 0.05
) -> SPRTConfig | None:
    """Mimics the plugin baseline: the passing test run plus BASELINE_RUNS - 1 reruns; None when rejected as flaky."""
    baseline = [True] + [rng.random() < baseline_p for _ in range(BASELINE_RUNS - 1)]  # NOSONAR
    return config_from_baseline(baseline, delta=delta, max_steps=max_steps, alpha=alpha)


def run_full_flow_simulation(
    baseline_p: float,
    mutant_p: float,
    delta: float = 0.30,
    max_steps: int = 20,
    trials: int = 10_000,
    seed: int = 42,
    family_size: int = FAMILY_SIZE,
    alpha: float = 0.05,
) -> SimulationStats:
    """Simulates the plugin decision path: baseline runs -> Laplace p0 -> SPRT on the mutant.

    Rates are over baselines that were accepted; rejected (flaky) baselines are reported in pct_rejected.
    pct_any_killed is the share of accepted baselines where at least one of family_size further mutants with the
    same true pass rate is KILLED; those mutants share the baseline p0, so their verdicts are correlated.
    """
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be an integer >= 1")
    if type(family_size) is not int or family_size < 1:
        raise ValueError("family_size must be an integer >= 1")
    if not (0.0 <= baseline_p <= 1.0 and 0.0 <= mutant_p <= 1.0):
        raise ValueError("baseline_p and mutant_p must be in [0, 1]")

    rng = random.Random(seed)
    family_rng = random.Random(seed + 1)
    decisions: list[Decision] = []
    steps: list[int] = []
    any_killed = 0

    def mutant_evaluator() -> bool:
        return rng.random() < mutant_p  # NOSONAR

    def family_evaluator() -> bool:
        return family_rng.random() < mutant_p  # NOSONAR

    for _ in range(trials):
        config = _baseline_config(rng, baseline_p, delta, max_steps, alpha)
        if config is None:
            continue
        sprt = SPRT(config)
        result = sprt.run_evaluator(mutant_evaluator)
        decisions.append(result.decision)
        steps.append(result.sample_count)
        any_killed += any(sprt.run_evaluator(family_evaluator).decision == Decision.KILLED for _ in range(family_size))

    rejected = (trials - len(decisions)) / trials * 100.0
    if not decisions:
        return SimulationStats(mutant_p, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, rejected)
    return _tally(decisions, steps, mutant_p, rejected, any_killed / len(decisions) * 100.0)


def run_test_family_simulation(
    baseline_p: float, tests: int, trials: int = 10_000, seed: int = 42, alpha: float = 0.05, delta: float = 0.30
) -> float:
    """Percent of trials where one unchanged mutant is KILLED by at least one of `tests` tests of a target.

    Each test has its own baseline (all with pass rate baseline_p) and runs its own SPRT at `alpha` (the plugin passes
    alpha / T); a test whose baseline is rejected as flaky does not run the mutant and counts as not killing it. This is T tests on one mutant,
    unlike family_size above, which is many mutants on one baseline.
    """
    rng = random.Random(seed)

    def passes() -> bool:
        return rng.random() < baseline_p  # NOSONAR

    killed = 0
    for _ in range(trials):
        for _ in range(tests):
            config = _baseline_config(rng, baseline_p, delta, 20, alpha)
            if config and SPRT(config).run_evaluator(passes).decision == Decision.KILLED:
                killed += 1
                break
    return killed / trials * 100.0


def run_fixed_n_flow(
    baseline_p: float, mutant_p: float, n: int, delta: float = 0.30, trials: int = 10_000, seed: int = 42
) -> float:
    """Percent KILLED by a fixed-N exact binomial test at the plugin's estimated p0, over accepted baselines."""
    rng = random.Random(seed)
    killed = accepted = 0
    for _ in range(trials):
        config = _baseline_config(rng, baseline_p, delta, max_steps=1)
        if config is None:
            continue
        accepted += 1
        passes = sum(rng.random() < mutant_p for _ in range(n))  # NOSONAR
        killed += fixed_n_decision(passes, n, config.p0, config.alpha)
    return killed / accepted * 100.0 if accepted else 0.0


def run_pass_rate_simulation(true_p: float, trials: int = 10_000, seed: int = 42) -> tuple[float, float]:
    """Returns (pass %, mean samples) of evaluate_pass_rate with its default arguments."""
    rng = random.Random(seed)
    results = [evaluate_pass_rate(lambda: rng.random() < true_p) for _ in range(trials)]  # NOSONAR
    return sum(r.passed for r in results) / trials * 100.0, sum(r.sample_count for r in results) / trials


@cache
def fixed_n_decision(passes: int, n: int, p0: float, alpha: float) -> bool:
    """One-sided exact binomial test: KILLED iff P(X <= passes | n, p0) <= alpha."""
    return binom_cdf(n, passes, p0) <= alpha


def format_test_family_report(trials: int) -> str:
    """Scenario 3c: T tests on one target; each SPRT runs at alpha / T, which is what the plugin does."""
    lines = [
        "=" * 100,
        " Scenario 3c: T tests on one target, one mutant, alpha / T per SPRT (Bonferroni), max_steps=20, delta=0.30",
        " False kill %: an unchanged mutant is KILLED by any of T tests, each with its own 10-run baseline",
        "-" * 100,
        f"{'Base P':<7} | " + " | ".join(f"T={t}: alpha, alpha/T".ljust(24) for t in TEST_COUNTS),
    ]
    for base in (0.90, 0.85, 0.80):
        cells = [
            f"{run_test_family_simulation(base, t, trials):5.1f}, "
            f"{run_test_family_simulation(base, t, trials, alpha=0.05 / t):5.1f}".ljust(24)
            for t in TEST_COUNTS
        ]
        lines.append(f"{base:<7.2f} | " + " | ".join(cells))
    lines += ["-" * 100, " Drop of exactly delta (0.90 -> 0.60), one mutant, alpha / T:"]
    for t in TEST_COUNTS:
        s = run_full_flow_simulation(0.90, 0.60, trials=trials, family_size=1, alpha=0.05 / t)
        lines.append(
            f"  T={t:<3} KILLED {s.pct_killed:5.1f}%  INCONCLUSIVE {s.pct_inconclusive:5.1f}%  "
            f"SURVIVED {s.pct_survived:5.1f}%  ASN {s.asn:.1f}"
        )
    return "\n".join(lines)


def main() -> None:
    trials = 10_000
    config_1 = SPRTConfig(alpha=0.05, beta=0.10, p0=0.90, p1=0.60, max_steps=20)
    stats_1 = [run_simulation(config_1, p, trials=trials) for p in [0.95, 0.90, 0.85, 0.75, 0.60, 0.40, 0.10, 0.0]]
    print_simulation_report("Scenario 1: Standard LLM Eval (p0=0.90, p1=0.60, max_steps=20)", config_1, stats_1)

    config_2 = SPRTConfig.from_absolute_drop(p0=0.75, delta=0.25, alpha=0.05, beta=0.10, max_steps=25)
    stats_2 = [run_simulation(config_2, p, trials=trials) for p in [0.85, 0.75, 0.65, 0.50, 0.35, 0.10, 0.0]]
    print_simulation_report(
        "Scenario 2: Flaky Baseline Eval (p0=0.75, delta=0.25 -> p1=0.50, max_steps=25)", config_2, stats_2
    )

    pairs = [(base, mutant) for base in FLOW_BASELINES for mutant in (base, round(base - 0.30, 2))]
    pairs += [(0.95, 0.30), (0.95, 0.0)]
    flow_rows = [(base, run_full_flow_simulation(base, mutant, trials=trials)) for base, mutant in pairs]
    print(
        format_full_flow_report(
            "Scenario 3: Full plugin flow (10-run Laplace baseline -> delta=0.30 SPRT, max_steps=20)", flow_rows
        )
    )
    fixed_rows = [
        (base, mutant, {n: run_fixed_n_flow(base, mutant, n, trials=trials) for n in FIXED_SIZES})
        for base, mutant in pairs
    ]
    print(
        format_fixed_n_report(
            "Scenario 3b: same flow, fixed-N exact binomial test at alpha=0.05 (KILLED %)", fixed_rows
        )
    )
    print(format_test_family_report(trials))

    print("=" * 80)
    print(" Scenario 4: assert_pass_rate defaults (min_rate=0.90, tolerance=0.20, confidence=0.95, max_samples=50)")
    print("-" * 80)
    print(f"{'True P':<8} | {'PASSED %':<10} | {'ASN (Mean)'}")
    print("-" * 80)
    for true_p in [0.95, 0.90, 0.85, 0.80, 0.70, 0.60]:
        pct_passed, asn = run_pass_rate_simulation(true_p, trials=trials)
        print(f"{true_p:<8.2f} | {pct_passed:<10.2f} | {asn:.2f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
