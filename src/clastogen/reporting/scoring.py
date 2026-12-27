from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import TypedDict

from clastogen.core.models import (
    BEHAVIOR_ORDER,
    Behavior,
    MutantExecution,
    MutantStatus,
    MutationSummary,
    OracleRecord,
    RuleCoverage,
)
from clastogen.stats.assertions import compute_wilson_interval
from clastogen.stats.sprt import MAX_FIXED_N

_PRECEDENCE = (
    MutantStatus.KILLED,
    MutantStatus.SURVIVED,
    MutantStatus.INCONCLUSIVE,
    MutantStatus.ERROR,
    MutantStatus.SKIPPED,
    MutantStatus.UNMEASURED,
    MutantStatus.SUPPRESSED,
)
_RANK = {status: rank for rank, status in enumerate(_PRECEDENCE)}
MEASURED = frozenset({MutantStatus.KILLED, MutantStatus.SURVIVED, MutantStatus.INCONCLUSIVE})

MERGE_NOTE = (
    "A mutant is killed if any test kills it; a rule's mutants are those that were measured; "
    "the test named is the lowest test ID among the killers."
)


def rule_coverage(
    unique: tuple[MutantExecution, ...], constraints: Iterable[tuple[str, str]]
) -> tuple[RuleCoverage, ...]:
    """Tallies the merged measured mutants of each rule; the rules sort by (target, text)."""
    measured: dict[tuple[str, str], list[MutantExecution]] = defaultdict(list)
    for r in unique:
        if r.status in MEASURED:
            for rule in set(r.rules):
                measured[r.target, rule].append(r)
    rows: list[RuleCoverage] = []
    for target, rule in sorted(set(constraints)):
        mutants = measured[target, rule]
        killers = [r.test_id for r in mutants if r.status == MutantStatus.KILLED]
        rows.append(
            RuleCoverage(
                target=target,
                rule=rule,
                killed=len(killers),
                mutants=len(mutants),
                killed_by=min(killers, default=None),
            )
        )
    return tuple(rows)


def summarize(
    results: Iterable[MutantExecution],
    constraints: Iterable[tuple[str, str]] = (),
    oracle: Iterable[OracleRecord] = (),
    unmutated: Iterable[tuple[str, str]] = (),
    tests: Mapping[str, int] | None = None,
) -> MutationSummary:
    """Merges records per mutant by status precedence and scores killed / (killed + survived + inconclusive).

    constraints are the (target, rule) pairs extracted from the prompts; each is killed, survived (measured, never
    killed) or untested (no mutant measured), whatever the score says. A mutant gets the strongest label of any probe
    in oracle (changed, then suspected, then no_change_found), so a probe added later can only raise a label.
    unmutated are the (target, sentence) pairs that rule discovery skipped.
    """
    behavior: dict[str, Behavior] = {}
    for o in oracle:
        behavior[o.mutant_id] = max(behavior.get(o.mutant_id, o.label), o.label, key=BEHAVIOR_ORDER.index)
    merged: dict[str, MutantExecution] = {}
    calls = fixed_calls = 0
    for r in results:
        if r.sample_count is not None:
            calls += r.sample_count
            # No fixed N up to MAX_FIXED_N exists, so MAX_FIXED_N is a lower bound and the saving is never overstated.
            fixed_calls += MAX_FIXED_N if r.fixed_n is None else r.fixed_n
        current = merged.get(r.mutant_id)
        if current is None or (_RANK[r.status], r.test_id) < (_RANK[current.status], current.test_id):
            merged[r.mutant_id] = r

    unique = tuple(merged[m_id] for m_id in sorted(merged))
    behavior = {m_id: v for m_id, v in behavior.items() if m_id in merged and merged[m_id].status in MEASURED}
    counts = dict.fromkeys(MutantStatus, 0)
    for r in unique:
        counts[r.status] += 1

    measurable = sum(counts[status] for status in MEASURED)
    score = counts[MutantStatus.KILLED] / measurable * 100.0 if measurable else None

    return MutationSummary(
        results=unique,
        counts=counts,
        score=score,
        calls=calls,
        fixed_calls=fixed_calls,
        rules=rule_coverage(unique, constraints),
        unmutated=tuple(sorted(set(unmutated))),
        tests=dict(sorted((tests or {}).items())),
        behavior=behavior,
    )


def weakest_first(rules: Iterable[RuleCoverage]) -> list[RuleCoverage]:
    """Orders rules untested, survived, killed, so a cut list hides the best protected ones."""
    return sorted(rules, key=lambda r: ("untested", "survived", "killed").index(r.status))


def execution_warning(results: Iterable[MutantExecution], executions: Iterable[MutantExecution]) -> str | None:
    """Keep individual errors visible even when stronger verdicts win the score."""
    failed = {r.mutant_id for r in executions if r.status == MutantStatus.ERROR}
    if not failed:
        return None
    hidden = sum(r.mutant_id in failed and r.status != MutantStatus.ERROR for r in results)
    if not hidden:
        return None
    return f"{hidden} mutant(s) had errors in other tests. Review the JSON executions before relying on the score."


def survivor_tests(executions: Iterable[MutantExecution]) -> dict[str, list[str]]:
    """Maps each mutant to every test that still passed with it."""
    passed_in: dict[str, list[str]] = {}
    for e in executions:
        if e.status == MutantStatus.SURVIVED:
            passed_in.setdefault(e.mutant_id, []).append(e.test_id)
    return passed_in


_QUADRANT: dict[tuple[Behavior, bool], str] = {
    ("changed", True): "caught",
    ("changed", False): "blind_spots",
    ("no_change_found", True): "false_kills",
    ("no_change_found", False): "no_change_found",
    ("suspected", True): "suspected",
    ("suspected", False): "suspected",
}


class ExposureCounts(TypedDict):
    """Cross-tabulation of measured mutants against oracle behavior labels."""

    caught: int
    blind_spots: int
    no_change_found: int
    false_kills: int
    suspected: int
    unlabelled: int
    exposure_percent: float | None


def exposure(summary: MutationSummary) -> ExposureCounts | None:
    """Crosses the measured mutants' kill status with the oracle's label (not killed includes INCONCLUSIVE).

    Returns None when no probe ran. suspected counts killed and surviving mutants alike and stays out of the other
    quadrants. exposure_percent is the share of the behavior-changing mutants that were killed, None when no mutant
    changed behavior.
    """
    if not summary.behavior:
        return None
    counts = dict.fromkeys(("caught", "blind_spots", "no_change_found", "false_kills", "suspected", "unlabelled"), 0)
    for r in summary.results:
        if r.status in MEASURED:
            label = summary.behavior.get(r.mutant_id)
            counts["unlabelled" if label is None else _QUADRANT[label, r.status == MutantStatus.KILLED]] += 1
    changed_total = counts["caught"] + counts["blind_spots"]
    return {
        "caught": counts["caught"],
        "blind_spots": counts["blind_spots"],
        "no_change_found": counts["no_change_found"],
        "false_kills": counts["false_kills"],
        "suspected": counts["suspected"],
        "unlabelled": counts["unlabelled"],
        "exposure_percent": counts["caught"] / changed_total * 100.0 if changed_total else None,
    }


def operator_rates(summary: MutationSummary) -> dict[str, tuple[int, int]]:
    """Maps each operator to (killed, measured) over the merged results, with the score's denominator."""
    rates: dict[str, tuple[int, int]] = {}
    for r in summary.results:
        if r.status in MEASURED:
            killed, measured = rates.get(r.operator_name, (0, 0))
            rates[r.operator_name] = (killed + (r.status == MutantStatus.KILLED), measured + 1)
    return dict(sorted(rates.items()))


def score_interval(summary: MutationSummary) -> tuple[float, float] | None:
    """Returns the Wilson 95% interval of the score in percent, or None when no mutant was measured.

    It treats the measured mutants as independent trials, which they are not, and it leaves out the SPRT error rate.
    """
    measurable = sum(summary.counts[s] for s in MEASURED)
    if not measurable:
        return None
    low, high = compute_wilson_interval(summary.counts[MutantStatus.KILLED], measurable)
    return low * 100.0, high * 100.0


def below_threshold(summary: MutationSummary, threshold: float) -> bool:
    """A session without measurable mutants fails any positive threshold."""
    if summary.score is None:
        return threshold > 0.0
    return summary.score < threshold
