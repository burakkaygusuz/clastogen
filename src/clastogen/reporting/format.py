"""Shared display labels and one-line formatters used across report formats."""

from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple, assert_never

from clastogen.core.models import DELETED, MutantExecution, MutantStatus, MutationSummary, RuleCoverage
from clastogen.reporting.scoring import MEASURED, exposure, hidden_errors, operator_rates, score_interval


class StatusStyle(NamedTuple):
    label: str
    color: str
    markup: dict[str, bool]


# In display order: what needs attention comes first.
STATUS_STYLES = {
    MutantStatus.SURVIVED: StatusStyle("✗ SURVIVED", "var(--survived)", {"red": True, "bold": True}),
    MutantStatus.INCONCLUSIVE: StatusStyle("? INCONCLUSIVE", "var(--inconclusive)", {"yellow": True}),
    MutantStatus.ERROR: StatusStyle("! ERROR", "var(--error)", {"purple": True}),
    MutantStatus.KILLED: StatusStyle("✓ KILLED", "var(--killed)", {"green": True}),
    MutantStatus.SKIPPED: StatusStyle("↷ SKIPPED", "var(--other)", {"light": True}),
    MutantStatus.UNMEASURED: StatusStyle("◌ UNMEASURED", "var(--other)", {"light": True}),
    MutantStatus.SUPPRESSED: StatusStyle("⊘ SUPPRESSED", "var(--suppressed)", {"light": True}),
}
_STATUS_ORDER = {status: i for i, status in enumerate(STATUS_STYLES)}

KILL_HINTS = {
    "delete_constraint": "The agent obeys the rule for an input that needs the rule.",
    "invert_negation": "The agent refuses the action or does the action that the rule names.",
    "weaken_modal": "The agent obeys the rule when the user asks it to break the rule.",
    "change_threshold": "Use a value between the old limit and the new limit.",
    "drop_exception": "Use an input that falls under the exception. Assert that the exception still applies.",
    "flip_comparator": "Use a value that passes only the original bound.",
    "scope_swap": "Use an input that needs the rule in every case, not in one case.",
    "delete_section": "Assert the behavior that the section or the example teaches.",
    "delete_example": "Assert the behavior that the section or the example teaches.",
}


def kill_hint(r: MutantExecution) -> str | None:
    """Returns the assertion hint for a survivor, None for every other status."""
    return KILL_HINTS.get(r.operator_name) if r.status == MutantStatus.SURVIVED else None


def by_status(results: Sequence[MutantExecution]) -> list[MutantExecution]:
    return sorted(results, key=lambda r: _STATUS_ORDER[r.status])


def tests_shown(r: MutantExecution, passed_in: dict[str, list[str]]) -> list[str]:
    """The killer of a killed mutant, else every test that still passed with it."""
    return [r.test_id] if r.status == MutantStatus.KILLED else passed_in.get(r.mutant_id, [r.test_id])


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def test_names(executions: Sequence[MutantExecution]) -> dict[str, str]:
    """Maps each test id to its short name, or to the full id when two short names clash."""
    short = {e.test_id: e.test_id.split("::", 1)[-1] for e in executions}
    clashes = {n for n, c in Counter(short.values()).items() if c > 1}
    return {t: t if n in clashes else n for t, n in short.items()}


def change_lines(r: MutantExecution, verbose: bool) -> list[str]:
    """The exact edit as a diff, on one line each; only a long deletion is cut, because it hides no difference."""
    original, mutated = (" ".join(text.split()) for text in (r.original_snippet, r.mutated_snippet))
    if mutated in ("", DELETED):
        return [f"- {original if verbose else clip(original, 200)}"]
    return [f"- {original}", f"+ {mutated}"]


def rule_line(r: RuleCoverage) -> str:
    """Returns the evidence of one rule, shared by the terminal and the Markdown report."""
    if r.status == "untested":
        return "untested: no measured mutant"
    line = f"{r.status}: {r.killed} of {r.mutants} mutants killed"
    return f"{line} by {r.killed_by.split('::')[-1]}" if r.killed_by is not None else line


def behavior_label(summary: MutationSummary, mutant_id: str) -> str | None:
    """Returns the oracle's label of a mutant, or None when no probe measured it.

    The oracle can fail to find a drop but cannot prove there is none, so it never says "equivalent".
    """
    label = summary.behavior.get(mutant_id)
    match label:
        case None:
            return None
        case "changed":
            return "behavior changed"
        case "suspected":
            return "behavior suspected"
        case "no_change_found":
            return "no behavior change found"
        case _:
            assert_never(label)


def exposure_line(summary: MutationSummary) -> str | None:
    """Returns the second axis next to the score, or None when no probe ran."""
    if (e := exposure(summary)) is None:
        return None
    percent = e["exposure_percent"]
    head = (
        "Behavior-changing mutants killed: N/A (no mutant changed behavior)"
        if percent is None
        else f"Behavior-changing mutants killed: {e['caught']} of {e['caught'] + e['blind_spots']} ({percent:.1f}%)"
    )
    return (
        f"{head}; defects: {e['blind_spots']} blind spots, {e['false_kills']} killed without a behavior change; "
        f"not proven: {e['no_change_found']} survived with no behavior change found (no proof of equivalence), "
        f"{e['unlabelled']} unlabelled (no probe measured them); "
        f"suspected: {e['suspected']} (a drop of delta is not ruled out)"
    )


def probe_gap_lines(summary: MutationSummary) -> list[str]:
    """Returns one line per probe and reason for the mutants that the probe could not measure."""
    missed: Counter[tuple[str, str]] = Counter()
    for gap in summary.probe_gaps:
        missed[gap.test_id, gap.reason] += len(gap.mutant_ids)
    return [
        f"Probe {test_id.split('::')[-1]} did not measure {n} mutant(s): {reason}"
        for (test_id, reason), n in missed.items()
    ]


def hidden_error_lines(summary: MutationSummary, executions: Sequence[MutantExecution]) -> list[str]:
    """Returns one line per test and reason for the errors that another test's verdict hides."""
    return [
        f"{test_id.split('::')[-1]} gave no verdict on {n} mutant(s): {error}"
        for (test_id, error), n in hidden_errors(summary, executions).items()
    ]


def operator_line(summary: MutationSummary) -> str | None:
    """Returns the per-operator kill counts, or None when no mutant was measured."""
    rates = operator_rates(summary)
    if not rates:
        return None
    return "By operator: " + ", ".join(f"{op} {k}/{n} ({k / n:.0%})" for op, (k, n) in rates.items())


def coverage_line(summary: MutationSummary) -> str | None:
    """Returns the constraint coverage text, or None when no constraint was extracted."""
    if summary.coverage is None:
        return None
    untested = len(summary.untested)
    return (
        f"Constraint Coverage: {summary.constraints_killed} of {summary.constraints_total} constraints killed "
        f"({summary.coverage:.1f}%); {summary.constraints_survived} survived or inconclusive, {untested} untested"
    )


def calls_line(summary: MutationSummary) -> str | None:
    """Returns the SPRT call count against a fixed-N test with the same error rates, or None when nothing was sampled."""
    if not summary.fixed_calls:
        return None
    saved = (summary.fixed_calls - summary.calls) * 100 // summary.fixed_calls
    outcome = f"{saved}% fewer" if summary.calls < summary.fixed_calls else "no saving"
    return f"Calls: {summary.calls} (a fixed-N test with the same error rates needs {summary.fixed_calls}: {outcome})"


def score_line(summary: MutationSummary) -> str:
    """Returns the one-line score text shared by the terminal summary and the Markdown report."""
    score = "N/A" if summary.score is None else f"{summary.score:.1f}%"
    counts = summary.counts
    killed = counts[MutantStatus.KILLED]
    detail = f"{killed} of {sum(counts[s] for s in MEASURED)} killed"
    unscored = (MutantStatus.ERROR, MutantStatus.SKIPPED, MutantStatus.UNMEASURED, MutantStatus.SUPPRESSED)
    if excluded := [f"{n} {s.value.lower()}" for s in unscored if (n := counts[s])]:
        detail += f"; not scored: {', '.join(excluded)}"
    line = f"Mutation Score: {score} ({detail})"
    if interval := score_interval(summary):
        line += f"; Wilson 95% CI {interval[0]:.1f}%-{interval[1]:.1f}%"
    return line
