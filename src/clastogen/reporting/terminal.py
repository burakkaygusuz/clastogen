"""Writes the Clastogen summary into pytest's terminal report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

from clastogen.core.config import ClastogenPluginState, RunPlan
from clastogen.core.models import BODY_ERROR, MutantExecution, MutantStatus, MutationSummary
from clastogen.reporting.format import (
    STATUS_LABELS,
    behavior_label,
    by_status,
    calls_line,
    coverage_line,
    exposure_line,
    kill_hint,
    operator_line,
    score_line,
)
from clastogen.reporting.scoring import below_threshold, execution_warning, survivor_tests
from clastogen.reporting.terminal_sections import (
    _write_baselines,
    _write_nothing_to_report,
    _write_rules,
    _write_unused,
)

if TYPE_CHECKING:
    from clastogen.reporting.terminal_sections import _TerminalReporter

_STATUS_MARKUP: dict[MutantStatus, dict[str, bool]] = {
    MutantStatus.SURVIVED: {"red": True, "bold": True},
    MutantStatus.INCONCLUSIVE: {"yellow": True},
    MutantStatus.ERROR: {"purple": True},
    MutantStatus.KILLED: {"green": True},
    MutantStatus.SKIPPED: {"light": True},
    MutantStatus.UNMEASURED: {"light": True},
    MutantStatus.SUPPRESSED: {"light": True},
}


def _test_names(executions: Sequence[MutantExecution]) -> dict[str, str]:
    """Maps each test id to its short name, or to the full id when two short names clash."""
    short = {e.test_id: e.test_id.split("::", 1)[-1] for e in executions}
    clashes = {n for n, c in Counter(short.values()).items() if c > 1}
    return {t: t if n in clashes else n for t, n in short.items()}


def _run_details(r: MutantExecution, show_target: bool, verbose: bool) -> list[str]:
    """The target (only with several targets), run count and, with -v, the LLR of one result."""
    details = [r.target] if show_target else []
    if r.sample_count is not None:
        details.append(f"{r.sample_count} runs")
    if verbose and r.llr is not None:
        details.append(f"LLR={r.llr:+.2f}")
    return details


def _write_mutants(
    terminalreporter: _TerminalReporter, executions: Sequence[MutantExecution], summary: MutationSummary
) -> None:
    """Prints one block per mutant in STATUS_LABELS order: status line, description and the assertion that would kill it."""
    verbose = terminalreporter.config.get_verbosity() > 0
    show_target = len({r.target for r in summary.results}) > 1
    name = _test_names(executions)
    passed_in = {m: [name[t] for t in tests] for m, tests in survivor_tests(executions).items()}

    for r in by_status(summary.results):
        details = [f"[{r.mutant_id}]", *_run_details(r, show_target, verbose)]
        if r.status == MutantStatus.KILLED:
            details.append(f"by {name[r.test_id]}")
        if r.status == MutantStatus.SURVIVED:
            details.append(f"passed in {', '.join(passed_in[r.mutant_id])}")
        if r.error is not None:
            details.append(f"[{r.error}]")
        if (label := behavior_label(summary, r.mutant_id)) is not None:
            details.append(label)
        terminalreporter.write_line(f"{STATUS_LABELS[r.status]:<14}  {'  '.join(details)}", **_STATUS_MARKUP[r.status])
        terminalreporter.write_line(f"    {r.description}", light=True)
        if (hint := kill_hint(r)) is not None:
            terminalreporter.write_line(f"    Assert: {hint}", light=True)


def _write_outcome_notes(terminalreporter: _TerminalReporter, summary: MutationSummary) -> None:
    survived = summary.counts[MutantStatus.SURVIVED]
    if survived:
        terminalreporter.write_line(f"{survived} survived: your tests still pass with these prompt faults.", red=True)
        terminalreporter.write_line(
            "    Add an assertion that fails for each one, or suppress its ID in .clastogen/suppressions.toml.",
            light=True,
        )
    inconclusive = summary.counts[MutantStatus.INCONCLUSIVE]
    if inconclusive:
        split = max(
            (summary.tests.get(r.target, 1) for r in summary.results if r.status == MutantStatus.INCONCLUSIVE),
            default=1,
        )
        hint = (
            f" With {split} tests on one target, alpha is divided by {split}: that needs more runs."
            if split > 1
            else ""
        )
        terminalreporter.write_line(
            f"{inconclusive} inconclusive: no decision after max_steps runs.{hint} Increase max_steps or delta.",
            yellow=True,
        )

    # `in`, not `==`: a baseline crash is prefixed ("baseline: ...") and also comes from the test body.
    body_errors = sum(r.status == MutantStatus.ERROR and BODY_ERROR in (r.error or "") for r in summary.results)
    if body_errors:
        terminalreporter.write_line(
            f"{body_errors} error(s) from an exception in the test body. If the exception means a bad reply, "
            "catch it and call pytest.fail so the run counts as failed.",
            yellow=True,
        )


def _write_summary(
    terminalreporter: _TerminalReporter,
    state: ClastogenPluginState,
    summary: MutationSummary,
    fail_under: float | None,
) -> None:
    verbose = terminalreporter.config.get_verbosity() > 0
    terminalreporter.write_sep("=", "Clastogen Mutation Testing Summary", bold=True)
    _write_mutants(terminalreporter, state.executions, summary)
    _write_baselines(terminalreporter, state.baselines, verbose)
    if (warning := execution_warning(summary.results, state.executions)) is not None:
        terminalreporter.write_line(warning, yellow=True)
    _write_outcome_notes(terminalreporter, summary)

    if fail_under is None:
        ok = None if summary.score is None else not below_threshold(summary, 100.0)
    else:
        ok = not below_threshold(summary, fail_under)
    terminalreporter.write_line(score_line(summary), bold=True, green=ok is True, red=ok is False)
    if (calls := calls_line(summary)) is not None:
        terminalreporter.write_line(calls, light=True)
    if (line := exposure_line(summary)) is not None:
        terminalreporter.write_line(line, bold=True)
    if (line := operator_line(summary)) is not None:
        terminalreporter.write_line(line, light=True)
    if (line := coverage_line(summary)) is not None:
        terminalreporter.write_line(line, bold=True)
    _write_rules(terminalreporter, summary, verbose)


def write_preview(terminalreporter: _TerminalReporter, plans: list[RunPlan]) -> None:
    """Writes what a run would do for the collected marked tests; nothing was executed."""
    if not plans:
        terminalreporter.write_line("Clastogen: No @pytest.mark.clastogen tests collected.")
        return
    rules = {(p.target, rule) for p in plans for rule in p.rules}
    terminalreporter.write_sep("=", "Clastogen Preview (--collect-only: nothing was run)", bold=True)
    terminalreporter.write_line(
        f"{len(plans)} marked tests, {len(rules)} rules, {sum(p.mutants for p in plans)} mutant runs "
        f"({sum(p.suppressed for p in plans)} suppressed)",
        bold=True,
    )
    terminalreporter.write_line(
        f"At most {sum(p.calls for p in plans)} test calls in addition to the original tests.", light=True
    )
    terminalreporter.write_line("For cost estimates, include every model request each test makes.")
    terminalreporter.write_sep("=", bold=True)


def write(terminalreporter: _TerminalReporter, state: ClastogenPluginState, summary: MutationSummary) -> None:
    """Writes the summary of a --clastogen session, or the reason there is none."""
    fail_under = terminalreporter.config.getoption("--clastogen-fail-under", None)
    if summary.total == 0 and all(b.stable for b in state.baselines):
        _write_nothing_to_report(terminalreporter, state)
    else:
        _write_summary(terminalreporter, state, summary, fail_under)
        terminalreporter.write_sep("=", bold=True)
    _write_unused(terminalreporter, state)
