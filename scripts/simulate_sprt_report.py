from __future__ import annotations

from dataclasses import dataclass

from clastogen import SPRT, SPRTConfig
from clastogen.core.models import BASELINE_RUNS, MIN_BASELINE_RATE
from clastogen.stats.assertions import compute_wilson_interval
from clastogen.stats.sprt import fixed_sample_size

FAMILY_SIZE = 20
TEST_COUNTS = (1, 12, 50)


@dataclass
class SimulationStats:
    true_p: float
    trials: int
    pct_killed: float
    pct_survived: float
    pct_inconclusive: float
    asn: float
    min_steps: int
    max_steps: int
    pct_rejected: float = 0.0
    pct_any_killed: float = 0.0


def format_simulation_report(title: str, config: SPRTConfig, stats_list: list[SimulationStats]) -> str:
    sprt = SPRT(config)
    lines: list[str] = [
        "=" * 80,
        f" {title} ",
        f" Config: alpha={config.alpha}, beta={config.beta}, p0={config.p0:.2f}, p1={config.p1:.2f}, max_steps={config.max_steps}",
        f" Wald Thresholds: A (Killed) = +{sprt.threshold_a:.3f}, B (Survived) = {sprt.threshold_b:.3f}",
        "-" * 80,
        f"{'True P':<8} | {'KILLED %':<10} | {'SURVIVED %':<11} | {'INCONCLUSIVE %':<14} | {'ASN (Mean)':<10} | {'[Min, Max]'}",
        "-" * 80,
    ]
    for s in stats_list:
        note = ""
        if abs(s.true_p - config.p0) < 1e-4:
            note = f" (H0: False Kill = {s.pct_killed:.2f}%, nominal <= {config.alpha * 100:.1f}%)"
        elif abs(s.true_p - config.p1) < 1e-4:
            note = f" (H1: False Survive = {s.pct_survived:.2f}%, nominal <= {config.beta * 100:.1f}%)"

        lines.append(
            f"{s.true_p:<8.2f} | {s.pct_killed:<10.2f} | {s.pct_survived:<11.2f} | "
            f"{s.pct_inconclusive:<14.2f} | {s.asn:<10.2f} | [{s.min_steps}, {s.max_steps}]{note}"
        )
    fixed = fixed_sample_size(config)
    if fixed is None:
        raise ValueError(f"no fixed-N test within the sample cap for p0={config.p0:.3f}, p1={config.p1:.3f}")
    n, c = fixed
    lines.extend(["-" * 80, f" Fixed-N test, same alpha/beta: N={n}, KILLED if passes <= {c}"])
    lines.extend(
        f" p={s.true_p:.2f}: SPRT ASN {s.asn:.2f} vs fixed {n}, saves {(1 - s.asn / n) * 100:.1f}%, "
        f"{s.pct_inconclusive:.1f}% INCONCLUSIVE"
        for s in stats_list
        if abs(s.true_p - config.p0) < 1e-4 or abs(s.true_p - config.p1) < 1e-4
    )
    lines.extend(["=" * 80, ""])
    return "\n".join(lines)


def _with_ci(pct: float, n: int) -> str:
    """Formats a simulated percentage with its Wilson 95% interval."""
    if n == 0:
        return "n/a"
    low, high = compute_wilson_interval(round(pct * n / 100), n)
    return f"{pct:.2f} [{low * 100:.2f}, {high * 100:.2f}]"


def format_full_flow_report(
    title: str, rows: list[tuple[float, SimulationStats]], family_size: int = FAMILY_SIZE
) -> str:
    lines: list[str] = [
        "=" * 100,
        f" {title} ",
        f" Baseline: {BASELINE_RUNS} runs, Laplace p0 = (s+1)/(n+2), rejected if raw rate < {MIN_BASELINE_RATE:.2f}",
        " KILLED and SURVIVED show Wilson 95% intervals over accepted baselines",
        "-" * 100,
        (
            f"{'Base P':<7} | {'Mutant P':<8} | {'REJECTED %':<10} | {'KILLED %':<22} | {'SURVIVED %':<22} | "
            f"{'INCONCL. %':<10} | {'ASN'}"
        ),
        "-" * 100,
    ]
    for baseline_p, s in rows:
        lines.append(
            f"{baseline_p:<7.2f} | {s.true_p:<8.2f} | {s.pct_rejected:<10.2f} | {_with_ci(s.pct_killed, s.trials):<22} | "
            f"{_with_ci(s.pct_survived, s.trials):<22} | {s.pct_inconclusive:<10.2f} | {s.asn:.2f}"
        )
    lines.append("-" * 100)
    if unchanged := [s for baseline_p, s in rows if s.true_p == baseline_p]:
        lines.append(
            f" Unchanged mutants: worst false-kill rate {max(s.pct_killed for s in unchanged):.2f}%; "
            f"worst P(>= 1 false kill among {family_size} sharing one baseline) = "
            f"{max(s.pct_any_killed for s in unchanged):.1f}%"
        )
    lines.extend(["=" * 100, ""])
    return "\n".join(lines)


def format_fixed_n_report(title: str, rows: list[tuple[float, float, dict[int, float]]]) -> str:
    sizes = list(rows[0][2])
    lines: list[str] = [
        "=" * 80,
        f" {title} ",
        "-" * 80,
        f"{'Base P':<7} | {'Mutant P':<8} | " + " | ".join(f"{f'N={n}':<7}" for n in sizes),
        "-" * 80,
    ]
    lines.extend(
        f"{baseline_p:<7.2f} | {mutant_p:<8.2f} | " + " | ".join(f"{killed[n]:<7.2f}" for n in sizes)
        for baseline_p, mutant_p, killed in rows
    )
    lines.extend(["=" * 80, ""])
    return "\n".join(lines)


def print_simulation_report(title: str, config: SPRTConfig, stats_list: list[SimulationStats]) -> None:
    print(format_simulation_report(title, config, stats_list))
