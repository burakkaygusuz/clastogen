"""Secondary terminal report sections (baselines, rules, capped lists, notices)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from clastogen.core.config import ClastogenPluginState
from clastogen.core.models import (
    CUSTOM_OPERATOR,
    MIN_BASELINE_RATE,
    NOISY_BASELINE_RATE,
    BaselineRecord,
    BaselineState,
    MutantStatus,
    MutationSummary,
)
from clastogen.reporting.format import clip, rule_line
from clastogen.reporting.scoring import MERGE_NOTE, weakest_first

_SHOWN = 10


if TYPE_CHECKING:

    class _TerminalConfig(Protocol):
        def getoption(self, name: str, default: bool | float | None = None) -> bool | float | None: ...

        def get_verbosity(self) -> int: ...

    class _TerminalReporter(Protocol):
        @property
        def config(self) -> _TerminalConfig: ...

        def write_line(self, line: str, **markup: bool) -> None: ...

        def write_sep(self, sep: str, title: str = "", **markup: bool) -> None: ...


def _write_baselines(terminalreporter: _TerminalReporter, baselines: list[BaselineRecord], verbose: bool) -> None:
    """Writes one line for all stable baselines (one per test with -v) after the full list of flaky ones."""
    stable = [b for b in baselines if b.stable]
    flaky = [b for b in baselines if b.state is BaselineState.UNSTABLE]
    if flaky:
        title = f"Flaky tests (not mutated: baseline pass rate < {MIN_BASELINE_RATE:.0%})"
        terminalreporter.write_sep("-", title, yellow=True)
        for b in flaky:
            terminalreporter.write_line(
                f"  {b.test_id}: {b.successes}/{b.runs} baseline runs passed -> {b.target}", yellow=True
            )
    else:
        terminalreporter.write_sep("-")
    if noisy := [b for b in stable if b.noisy]:
        terminalreporter.write_line(
            f"Noisy baselines (pass rate < {NOISY_BASELINE_RATE:.0%}): false KILLs can exceed alpha for "
            + ", ".join(b.test_id for b in noisy),
            yellow=True,
        )
    if not stable:
        return
    if verbose:
        for b in stable:
            terminalreporter.write_line(
                f"Baseline {b.test_id}: {b.successes}/{b.runs} runs passed, p0={b.p0:.3f} -> {b.target}", light=True
            )
        return
    rates = sorted({f"{b.successes}/{b.runs}": b.successes / b.runs for b in stable}.items(), key=lambda kv: kv[1])
    passed = rates[0][0] if len(rates) == 1 else f"{rates[0][0]}-{rates[-1][0]}"
    terminalreporter.write_line(
        f"Baselines: {len(stable)} stable tests, {passed} runs passed (-v shows each test)", light=True
    )


def _write_capped(terminalreporter: _TerminalReporter, lines: list[str], verbose: bool) -> None:
    shown = lines if verbose else lines[:_SHOWN]
    for line in shown:
        terminalreporter.write_line(f"    {line}", light=True)
    if len(shown) < len(lines):
        terminalreporter.write_line(f"    … and {len(lines) - len(shown)} more (-v shows all)", light=True)


def _write_rules(terminalreporter: _TerminalReporter, summary: MutationSummary, verbose: bool) -> None:
    if summary.rules:
        terminalreporter.write_line(f"Rules, weakest first ({MERGE_NOTE})", yellow=True)
        _write_capped(
            terminalreporter, [f"{rule_line(r)}  {clip(r.rule, 60)}" for r in weakest_first(summary.rules)], verbose
        )
        suppressed = [
            r for r in summary.results if r.operator_name == CUSTOM_OPERATOR and r.status == MutantStatus.SUPPRESSED
        ]
        if any(
            not any(s.target == r.target and r.rule in s.rules for s in suppressed)
            for r in summary.rules
            if r.status == "untested"
        ):
            terminalreporter.write_line("    Untested: raise max_mutants, fix errors or add tests.", light=True)
    stray = sorted({r.description for r in summary.results if r.operator_name == CUSTOM_OPERATOR and not r.rules})
    if stray:
        terminalreporter.write_line(
            f"Custom mutants that match no single sentence (they run, but credit no rule): {'; '.join(stray)}",
            yellow=True,
        )
    if summary.unmutated:
        terminalreporter.write_line(
            "Unmutated sentences (no rule keyword or number, so no rule-level mutant):", yellow=True
        )
        _write_capped(terminalreporter, [clip(sentence, 100) for _, sentence in summary.unmutated], verbose)


def _write_unused(terminalreporter: _TerminalReporter, state: ClastogenPluginState) -> None:
    """Warns about suppressions and custom mutants that matched nothing in this run."""
    if state.marked_tests_count == 0:
        return
    unused = sorted(state.suppressed_mutants - {e.mutant_id for e in state.executions})
    if unused:
        terminalreporter.write_line(
            f"Suppressions matching no mutant in this run: {', '.join(unused)} (stale ID, or filtered out)", yellow=True
        )
    unused_targets = sorted({c.target for c in state.custom_mutants} - state.measured_targets)
    if unused_targets:
        terminalreporter.write_line(
            f"Custom mutants for targets no test measured in this run: {', '.join(unused_targets)} (no marked test, or filtered out)",
            yellow=True,
        )


def _write_nothing_to_report(terminalreporter: _TerminalReporter, state: ClastogenPluginState) -> None:
    config = terminalreporter.config
    if state.marked_tests_count == 0:
        terminalreporter.write_line("Clastogen: No @pytest.mark.clastogen tests executed.")
        return
    if state.oracle:
        hint = " Probes labelled mutants, but no suite test measured them."
    elif bool(config.getoption("--clastogen-oracle", False)):
        hint = ""
    else:
        hint = " Tests with oracle_samples are probes and run only with --clastogen-oracle."
    terminalreporter.write_line(f"Clastogen: 0 mutants generated across marked tests (check prompt constraints).{hint}")
