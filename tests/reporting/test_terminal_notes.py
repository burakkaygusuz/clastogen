from __future__ import annotations

from clastogen.core.config import ClastogenPluginState, RunPlan
from clastogen.core.models import (
    BaselineRecord,
    BaselineState,
    CustomMutant,
    MutantExecution,
    MutantStatus,
    OracleRecord,
)
from clastogen.core.records import Records
from clastogen.reporting import terminal
from clastogen.reporting.scoring import summarize
from tests.reporting.helpers import Reporter, write


def test_write_nothing_to_report_and_unused_warnings() -> None:
    assert write(ClastogenPluginState()) == ["Clastogen: No @pytest.mark.clastogen tests executed."]

    for use_oracle, mentions_probes in ((False, True), (True, False)):
        (line,) = write(ClastogenPluginState(marked_tests_count=1), **{"--clastogen-oracle": use_oracle})
        assert line.startswith("Clastogen: 0 mutants generated")
        assert ("run only with --clastogen-oracle" in line) is mentions_probes

    probed = write(
        ClastogenPluginState(
            marked_tests_count=1,
            suppressed_mutants={"stale_id"},
            custom_mutants=(CustomMutant(target="app:UNUSED", original="old", mutated="new", description="desc"),),
            records=Records(oracle=[OracleRecord("m1", "changed")]),
        )
    )
    assert any("Probes labelled mutants, but no suite test measured them." in line for line in probed)
    assert any("Suppressions matching no mutant in this run: stale_id" in line for line in probed)
    assert any("Custom mutants for targets no test measured in this run: app:UNUSED" in line for line in probed)


def test_write_preview_empty_and_populated() -> None:
    empty = Reporter()
    terminal.write_preview(empty, [])
    assert empty.lines == ["Clastogen: No @pytest.mark.clastogen tests collected."]

    populated = Reporter()
    plans = [
        RunPlan(test_id="t.py::test_a", target="app:P", rules=("r1", "r2"), mutants=3, suppressed=1, calls=60),
        RunPlan(test_id="t.py::test_b", target="app:P", rules=("r2",), mutants=2, suppressed=0, calls=40),
    ]
    terminal.write_preview(populated, plans)
    assert any("2 marked tests, 2 rules, 5 mutant runs (1 suppressed)" in line for line in populated.lines)
    assert any("At most 100 test calls" in line for line in populated.lines)


def test_write_baselines_flaky_noisy_and_stable() -> None:
    flaky_and_noisy = ClastogenPluginState(
        records=Records(
            baselines=[
                BaselineRecord(
                    test_id="t.py::test_flaky",
                    target="app:P",
                    successes=5,
                    runs=10,
                    p0=0.5,
                    state=BaselineState.UNSTABLE,
                ),
                BaselineRecord(
                    test_id="t.py::test_noisy",
                    target="app:P",
                    successes=8,
                    runs=10,
                    p0=0.75,
                    state=BaselineState.STABLE,
                ),
                BaselineRecord(
                    test_id="t.py::test_ok", target="app:P", successes=10, runs=10, p0=0.917, state=BaselineState.STABLE
                ),
            ]
        )
    )
    normal = write(flaky_and_noisy)
    assert any("Flaky tests (not mutated" in line for line in normal)
    assert any("t.py::test_flaky: 5/10 baseline runs passed -> app:P" in line for line in normal)
    assert any("Noisy baselines" in line and "t.py::test_noisy" in line for line in normal)
    assert not any("t.py::test_ok" in line for line in normal)

    verbose = write(flaky_and_noisy, verbosity=1)
    assert any("Baseline t.py::test_ok: 10/10 runs passed, p0=0.917 -> app:P" in line for line in verbose)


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
    state = ClastogenPluginState(marked_tests_count=1, records=Records(executions=executions))
    reporter = Reporter()
    terminal.write(reporter, state, summarize(executions, constraints, unmutated=sentences))

    start = next(i for i, line in enumerate(reporter.lines) if line.startswith("Rules"))
    end = next(i for i, line in enumerate(reporter.lines) if line.startswith("Mutation Score"))
    assert reporter.lines[start:end] == [
        "Rules without a kill:",
        *(f"    untested: no measured mutant  never {i}" for i in range(10)),
        "    … and 1 more (-v shows all)",
        "    Untested: raise max_mutants, fix errors or add tests.",
        "Unmutated sentences (no rule keyword or number). To test one, add it to .clastogen/mutants.toml:",
        *(f"    Sentence {i:02}." for i in range(10)),
        "    … and 2 more (-v shows all)",
    ]
