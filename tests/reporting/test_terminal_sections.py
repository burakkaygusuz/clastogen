from __future__ import annotations

from collections.abc import Sequence

from clastogen.core.config import ClastogenPluginState, RunPlan
from clastogen.core.models import (
    BaselineRecord,
    BaselineState,
    CustomMutant,
    MutantExecution,
    MutantStatus,
    OracleRecord,
)
from clastogen.reporting import terminal
from clastogen.reporting.scoring import summarize


class _Config:
    def __init__(self, verbosity: int = 0, **options: bool | float | None) -> None:
        self._verbosity = verbosity
        self._options = options

    def getoption(self, name: str, default: bool | float | None = None) -> bool | float | None:
        return self._options.get(name, default)

    def get_verbosity(self) -> int:
        return self._verbosity


class _Reporter:
    def __init__(self, verbosity: int = 0, **options: bool | float | None) -> None:
        self.config = _Config(verbosity=verbosity, **options)
        self.lines: list[str] = []

    def write_line(self, line: str, **_: bool) -> None:
        self.lines.append(line)

    def write_sep(self, sep: str, title: str = "", **_: bool) -> None:
        self.lines.append(f"{sep} {title}".strip())


def _write(
    state: ClastogenPluginState,
    *,
    verbosity: int = 0,
    constraints: Sequence[tuple[str, str]] = (),
    oracle: Sequence[OracleRecord] = (),
    unmutated: Sequence[tuple[str, str]] = (),
    **options: bool | float | None,
) -> list[str]:
    reporter = _Reporter(verbosity=verbosity, **options)
    summary = summarize(state.executions, constraints, oracle, unmutated, tests=state.tests)
    terminal.write(reporter, state, summary)
    return reporter.lines


def test_write_nothing_to_report_and_unused_warnings() -> None:
    assert _write(ClastogenPluginState()) == ["Clastogen: No @pytest.mark.clastogen tests executed."]

    for use_oracle, mentions_probes in ((False, True), (True, False)):
        (line,) = _write(ClastogenPluginState(marked_tests_count=1), **{"--clastogen-oracle": use_oracle})
        assert line.startswith("Clastogen: 0 mutants generated")
        assert ("run only with --clastogen-oracle" in line) is mentions_probes

    probed = _write(
        ClastogenPluginState(
            marked_tests_count=1,
            oracle=[OracleRecord("m1", "changed")],
            suppressed_mutants={"stale_id"},
            custom_mutants=(CustomMutant(target="app:UNUSED", original="old", mutated="new", description="desc"),),
        )
    )
    assert any("Probes labelled mutants, but no suite test measured them." in line for line in probed)
    assert any("Suppressions matching no mutant in this run: stale_id" in line for line in probed)
    assert any("Custom mutants for targets no test measured in this run: app:UNUSED" in line for line in probed)


def test_write_preview_empty_and_populated() -> None:
    empty = _Reporter()
    terminal.write_preview(empty, [])
    assert empty.lines == ["Clastogen: No @pytest.mark.clastogen tests collected."]

    populated = _Reporter()
    plans = [
        RunPlan(test_id="t.py::test_a", target="app:P", rules=("r1", "r2"), mutants=3, suppressed=1, calls=60),
        RunPlan(test_id="t.py::test_b", target="app:P", rules=("r2",), mutants=2, suppressed=0, calls=40),
    ]
    terminal.write_preview(populated, plans)
    assert any("2 marked tests, 2 rules, 5 mutant runs (1 suppressed)" in line for line in populated.lines)
    assert any("At most 100 test calls" in line for line in populated.lines)


def test_write_baselines_flaky_noisy_and_stable() -> None:
    flaky_and_noisy = ClastogenPluginState(
        baselines=[
            BaselineRecord(
                test_id="t.py::test_flaky", target="app:P", successes=5, runs=10, p0=0.5, state=BaselineState.UNSTABLE
            ),
            BaselineRecord(
                test_id="t.py::test_noisy", target="app:P", successes=8, runs=10, p0=0.75, state=BaselineState.STABLE
            ),
            BaselineRecord(
                test_id="t.py::test_ok", target="app:P", successes=10, runs=10, p0=0.917, state=BaselineState.STABLE
            ),
        ]
    )
    normal = _write(flaky_and_noisy)
    assert any("Flaky tests (not mutated" in line for line in normal)
    assert any("t.py::test_flaky: 5/10 baseline runs passed -> app:P" in line for line in normal)
    assert any("Noisy baselines" in line and "t.py::test_noisy" in line for line in normal)
    assert any("Baselines: 2 stable tests, 8/10-10/10 runs passed (-v shows each test)" in line for line in normal)

    verbose = _write(flaky_and_noisy, verbosity=1)
    assert any("Baseline t.py::test_ok: 10/10 runs passed, p0=0.917 -> app:P" in line for line in verbose)

    killed = MutantExecution(
        test_id="t.py::test_a",
        target="app:P",
        mutant_id="m1",
        description="Deleted constraint: 'x'",
        operator_name="delete_constraint",
        original_snippet="x",
        mutated_snippet="",
        status=MutantStatus.KILLED,
        rules=("x",),
    )
    single = _write(
        ClastogenPluginState(
            executions=[killed],
            baselines=[
                BaselineRecord(
                    test_id="t.py::test_ok", target="app:P", successes=10, runs=10, p0=0.917, state=BaselineState.STABLE
                )
            ],
        )
    )
    assert any("Baselines: 1 stable tests, 10/10 runs passed" in line for line in single)


def test_terminal_snapshot_of_per_rule_evidence_caps_rows_and_sentences() -> None:
    def run(test_id: str, mutant_id: str, rule: str, status: MutantStatus) -> MutantExecution:
        return MutantExecution(
            test_id=test_id,
            target="app:P",
            mutant_id=mutant_id,
            description="d",
            operator_name="op",
            original_snippet=rule,
            mutated_snippet="",
            status=status,
            rules=(rule,),
        )

    executions = [
        run("t.py::test_b", "m1", "never leak", MutantStatus.KILLED),
        run("t.py::test_a", "m1", "never leak", MutantStatus.KILLED),
        run("t.py::test_a", "m2", "never leak", MutantStatus.SURVIVED),
        run("t.py::test_a", "m3", "max 5", MutantStatus.SURVIVED),
    ]
    constraints = [("app:P", "never leak"), ("app:P", "max 5"), *(("app:P", f"never {i}") for i in range(10))]
    sentences = [("app:P", f"Sentence {i:02}.") for i in range(12)]
    state = ClastogenPluginState(executions=executions, marked_tests_count=1)
    reporter = _Reporter()
    terminal.write(reporter, state, summarize(executions, constraints, unmutated=sentences))

    start = next(i for i, line in enumerate(reporter.lines) if line.startswith("Rules"))
    assert reporter.lines[start:-1] == [
        "Rules, weakest first (A mutant is killed if any test kills it; a rule's mutants are those that were measured; the test named is the lowest test ID among the killers.)",
        *(f"    untested: no measured mutant  never {i}" for i in range(10)),
        "    … and 2 more (-v shows all)",
        "    Untested: raise max_mutants, fix errors or add tests.",
        "Unmutated sentences (no rule keyword or number, so no rule-level mutant):",
        *(f"    Sentence {i:02}." for i in range(10)),
        "    … and 2 more (-v shows all)",
    ]
