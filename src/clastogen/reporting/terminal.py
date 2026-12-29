"""Writes the Clastogen summary into pytest's terminal report: what needs work by default, everything with -v."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from clastogen.core.config import ClastogenPluginState, RunPlan
from clastogen.core.models import (
    CUSTOM_OPERATOR,
    MIN_BASELINE_RATE,
    NOISY_BASELINE_RATE,
    BaselineRecord,
    BaselineState,
    ErrorKind,
    MutantExecution,
    MutantStatus,
    MutationSummary,
)
from clastogen.reporting.format import (
    STATUS_STYLES,
    behavior_label,
    by_status,
    calls_line,
    change_lines,
    clip,
    coverage_line,
    exposure_line,
    hidden_error_lines,
    kill_hint,
    operator_line,
    probe_gap_lines,
    rule_line,
    score_line,
    test_names,
)
from clastogen.reporting.scoring import below_threshold, survivor_tests, weakest_first

_SHOWN = 10
_NEEDS_WORK = (MutantStatus.SURVIVED, MutantStatus.INCONCLUSIVE, MutantStatus.ERROR)

if TYPE_CHECKING:

    class _TerminalConfig(Protocol):
        def getoption(self, name: str, default: bool | float | None = None) -> bool | float | None: ...

        def get_verbosity(self) -> int: ...

    class _TerminalReporter(Protocol):
        @property
        def config(self) -> _TerminalConfig: ...

        def write_line(self, line: str, **markup: bool) -> None: ...

        def write_sep(self, sep: str, title: str = "", **markup: bool) -> None: ...


def _details(r: MutantExecution, name: dict[str, str], passed_in: dict[str, list[str]], verbose: bool) -> list[str]:
    details = [f"[{r.mutant_id}]", r.description if r.operator_name == CUSTOM_OPERATOR else r.operator_name]
    if verbose and r.llr is not None:
        details += [f"{r.sample_count} runs", f"LLR={r.llr:+.2f}"]
    if r.status == MutantStatus.KILLED:
        details.append(f"by {name[r.test_id]}")
    if r.status == MutantStatus.SURVIVED:
        details.append(f"passed in {', '.join(name[t] for t in passed_in[r.mutant_id])}")
    if r.error is not None:
        details.append(f"[{r.error}]")
    return details


def _write_mutants(
    tr: _TerminalReporter, executions: Sequence[MutantExecution], summary: MutationSummary, verbose: bool
) -> None:
    """Prints the mutants in STATUS_STYLES order; those that need work get their edit and the assertion to add."""
    show_target = len({r.target for r in summary.results}) > 1
    name = test_names(executions)
    passed_in = survivor_tests(executions)
    for r in by_status(summary.results):
        expected = r.status == MutantStatus.KILLED and summary.behavior.get(r.mutant_id) != "no_change_found"
        if expected and not verbose:
            continue
        details = _details(r, name, passed_in, verbose)
        details += [r.target] if show_target else []
        details += filter(None, [behavior_label(summary, r.mutant_id)])
        style = STATUS_STYLES[r.status]
        tr.write_line(f"{style.label:<14}  {'  '.join(details)}", **style.markup)
        if verbose or r.status in _NEEDS_WORK:
            for line in change_lines(r, verbose):
                tr.write_line(f"    {line}")
        if (hint := kill_hint(r)) is not None:
            tr.write_line(f"    Assert: {hint}", light=True)


def _write_baselines(tr: _TerminalReporter, baselines: list[BaselineRecord], verbose: bool) -> None:
    """Names the flaky and noisy baselines; -v adds the stable ones."""
    if flaky := [b for b in baselines if b.state is BaselineState.UNSTABLE]:
        tr.write_line(f"Flaky tests (not mutated: baseline pass rate < {MIN_BASELINE_RATE:.0%})", yellow=True)
        for b in flaky:
            tr.write_line(f"    {b.test_id}: {b.successes}/{b.runs} baseline runs passed -> {b.target}", yellow=True)
    if noisy := [b.test_id for b in baselines if b.noisy]:
        tr.write_line(
            f"Noisy baselines (pass rate < {NOISY_BASELINE_RATE:.0%}): false KILLs can exceed alpha for {', '.join(noisy)}",
            yellow=True,
        )
    for b in baselines:
        if verbose and b.stable:
            tr.write_line(
                f"Baseline {b.test_id}: {b.successes}/{b.runs} runs passed, p0={b.p0:.3f} -> {b.target}", light=True
            )


def _write_outcome_notes(tr: _TerminalReporter, summary: MutationSummary) -> None:
    if survived := summary.counts[MutantStatus.SURVIVED]:
        tr.write_line(f"{survived} survived: your tests still pass with these prompt changes.", red=True)
        tr.write_line(
            "    Add an assertion that fails for each one, or suppress its ID in .clastogen/suppressions.toml.",
            light=True,
        )
    inconclusive = [r for r in summary.results if r.status == MutantStatus.INCONCLUSIVE]
    if inconclusive:
        split = max(summary.tests.get(r.target, 1) for r in inconclusive)
        hint = (
            f" With {split} tests on one target, alpha is divided by {split}: that needs more runs."
            if split > 1
            else ""
        )
        tr.write_line(
            f"{len(inconclusive)} inconclusive: no decision after max_steps runs.{hint} Increase max_steps or delta.",
            yellow=True,
        )
    if body_errors := sum(r.error_kind is ErrorKind.TEST_BODY for r in summary.results):
        tr.write_line(
            f"{body_errors} error(s) from an exception in the test body. If the exception means a bad reply, "
            "catch it and call pytest.fail so the run counts as failed.",
            yellow=True,
        )


def _write_capped(tr: _TerminalReporter, lines: list[str], verbose: bool) -> None:
    shown = lines if verbose else lines[:_SHOWN]
    for line in shown:
        tr.write_line(f"    {line}", light=True)
    if len(shown) < len(lines):
        tr.write_line(f"    … and {len(lines) - len(shown)} more (-v shows all)", light=True)


def _write_rules(tr: _TerminalReporter, summary: MutationSummary, verbose: bool) -> None:
    if rules := [r for r in weakest_first(summary.rules) if verbose or r.status != "killed"]:
        tr.write_line("Rules, weakest first:" if verbose else "Rules without a kill:", yellow=True)
        _write_capped(tr, [f"{rule_line(r)}  {clip(r.rule, 60)}" for r in rules], verbose)
        suppressed = {
            (r.target, rule)
            for r in summary.results
            if r.operator_name == CUSTOM_OPERATOR and r.status == MutantStatus.SUPPRESSED
            for rule in r.rules
        }
        if any(r.status == "untested" and (r.target, r.rule) not in suppressed for r in rules):
            tr.write_line("    Untested: raise max_mutants, fix errors or add tests.", light=True)
    stray = sorted({r.description for r in summary.results if r.operator_name == CUSTOM_OPERATOR and not r.rules})
    if stray:
        tr.write_line(
            f"Custom mutants that match no single sentence (they run, but credit no rule): {'; '.join(stray)}",
            yellow=True,
        )
    if summary.unmutated:
        tr.write_line(
            "Unmutated sentences (no rule keyword or number). To test one, add it to .clastogen/mutants.toml:",
            yellow=True,
        )
        _write_capped(tr, [clip(sentence, 100) for _, sentence in summary.unmutated], verbose)


def _write_summary(tr: _TerminalReporter, state: ClastogenPluginState, summary: MutationSummary) -> None:
    verbose = tr.config.get_verbosity() > 0
    tr.write_sep("=", "Clastogen Mutation Testing Summary", bold=True)
    _write_mutants(tr, state.records.executions, summary, verbose)
    for line in hidden_error_lines(summary, state.records.executions):
        tr.write_line(line, yellow=True)
    _write_baselines(tr, state.records.baselines, verbose)
    _write_outcome_notes(tr, summary)
    _write_rules(tr, summary, verbose)

    fail_under = tr.config.getoption("--clastogen-fail-under", None)
    failed = below_threshold(summary, 100.0 if fail_under is None else fail_under)
    neutral = fail_under is None and summary.score is None
    tr.write_line(score_line(summary), bold=True, green=not neutral and not failed, red=not neutral and failed)
    for line in filter(None, (coverage_line(summary), exposure_line(summary))):
        tr.write_line(line, bold=True)
    details = (
        (operator_line(summary), calls_line(summary)) if verbose else ("-v adds kills, baselines and call counts.",)
    )
    for line in filter(None, details):
        tr.write_line(line, light=True)
    tr.write_sep("=", bold=True)


def write_preview(tr: _TerminalReporter, plans: list[RunPlan]) -> None:
    """Writes what a run would do for the collected marked tests; nothing was executed."""
    if not plans:
        tr.write_line("Clastogen: No @pytest.mark.clastogen tests collected.")
        return
    rules = {(p.target, rule) for p in plans for rule in p.rules}
    tr.write_sep("=", "Clastogen Preview (--collect-only: nothing was run)", bold=True)
    tr.write_line(
        f"{len(plans)} marked tests, {len(rules)} rules, {sum(p.mutants for p in plans)} mutant runs "
        f"({sum(p.suppressed for p in plans)} suppressed)",
        bold=True,
    )
    tr.write_line(f"At most {sum(p.calls for p in plans)} test calls in addition to the original tests.", light=True)
    tr.write_line("For cost estimates, include every model request each test makes.")
    tr.write_sep("=", bold=True)


def _write_unused(tr: _TerminalReporter, state: ClastogenPluginState) -> None:
    """Warns about suppressions and custom mutants that matched nothing in this run."""
    if unused := sorted(state.suppressed_mutants - {e.mutant_id for e in state.records.executions}):
        tr.write_line(
            f"Suppressions matching no mutant in this run: {', '.join(unused)} (stale ID, or filtered out)", yellow=True
        )
    if targets := sorted({c.target for c in state.custom_mutants} - set(state.records.targets)):
        tr.write_line(
            f"Custom mutants for targets no test measured in this run: {', '.join(targets)} (no marked test, or filtered out)",
            yellow=True,
        )


def _write_no_mutants(tr: _TerminalReporter, state: ClastogenPluginState) -> None:
    if state.records.oracle:
        hint = " Probes labelled mutants, but no suite test measured them."
    elif bool(tr.config.getoption("--clastogen-oracle", False)):
        hint = ""
    else:
        hint = " Tests with oracle_samples are probes and run only with --clastogen-oracle."
    tr.write_line(f"Clastogen: 0 mutants generated across marked tests (check prompt constraints).{hint}")


def write(tr: _TerminalReporter, state: ClastogenPluginState, summary: MutationSummary) -> None:
    """Writes the summary of a --clastogen session, or the reason there is none."""
    if summary.total or not all(b.stable for b in state.records.baselines):
        _write_summary(tr, state, summary)
    elif state.marked_tests_count:
        _write_no_mutants(tr, state)
    else:
        tr.write_line("Clastogen: No @pytest.mark.clastogen tests executed.")
    for line in probe_gap_lines(summary):
        tr.write_line(line, yellow=True)
    if state.marked_tests_count:
        _write_unused(tr, state)
