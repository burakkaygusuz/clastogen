from __future__ import annotations

from dataclasses import replace

from hypothesis import given
from hypothesis import strategies as st

from clastogen.core.config import ClastogenPluginState
from clastogen.core.models import CUSTOM_OPERATOR, ErrorKind, MutantExecution, MutantStatus, OracleRecord
from clastogen.core.records import Records
from clastogen.reporting import terminal
from clastogen.reporting.scoring import summarize
from tests.reporting.helpers import Reporter, write


def _execution(status: MutantStatus) -> MutantExecution:
    return MutantExecution(
        test_id="t.py::test_a",
        target="app:P",
        mutant_id="m1",
        description="Deleted constraint: 'x'",
        operator_name="delete_constraint",
        original_snippet="x",
        mutated_snippet="",
        status=status,
        error_kind=ErrorKind.TEST_BODY if status == MutantStatus.ERROR else None,
        rules=("x",),
    )


def test_write_summary_mutants_warnings_thresholds_and_lines() -> None:
    state = ClastogenPluginState(
        marked_tests_count=1,
        records=Records(
            tests={"app:A": 12, "app:B": 1},
            executions=[
                MutantExecution(
                    test_id="a/t.py::test_same",
                    target="app:A",
                    mutant_id="m_kill",
                    description="desc",
                    operator_name="op",
                    original_snippet="r",
                    mutated_snippet="",
                    status=MutantStatus.KILLED,
                    sample_count=4,
                    llr=2.5,
                    fixed_n=18,
                    rules=("r",),
                ),
                MutantExecution(
                    test_id="b/t.py::test_same",
                    target="app:A",
                    mutant_id="m_kill",
                    description="desc",
                    operator_name="op",
                    original_snippet="r",
                    mutated_snippet="",
                    status=MutantStatus.ERROR,
                    error="boom",
                    error_kind=ErrorKind.FIXTURE_RESET,
                    rules=("r",),
                ),
                MutantExecution(
                    test_id="a/t.py::test_same",
                    target="app:B",
                    mutant_id="m_surv",
                    description="Deleted constraint: 'x'",
                    operator_name="delete_constraint",
                    original_snippet="x",
                    mutated_snippet="",
                    status=MutantStatus.SURVIVED,
                    sample_count=3,
                    llr=-1.2,
                    fixed_n=18,
                    rules=("x",),
                ),
                MutantExecution(
                    test_id="a/t.py::test_same",
                    target="app:B",
                    mutant_id="b_inc",
                    description="d",
                    operator_name="op",
                    original_snippet="x",
                    mutated_snippet="",
                    status=MutantStatus.INCONCLUSIVE,
                    sample_count=5,
                    llr=0.1,
                    fixed_n=18,
                    rules=("x",),
                ),
                MutantExecution(
                    test_id="a/t.py::test_same",
                    target="app:A",
                    mutant_id="m_sup",
                    description="custom sup",
                    operator_name=CUSTOM_OPERATOR,
                    original_snippet="u",
                    mutated_snippet="",
                    status=MutantStatus.SUPPRESSED,
                    rules=("u",),
                ),
                MutantExecution(
                    test_id="a/t.py::test_same",
                    target="app:A",
                    mutant_id="m_stray",
                    description="stray custom",
                    operator_name=CUSTOM_OPERATOR,
                    original_snippet="s",
                    mutated_snippet="",
                    status=MutantStatus.KILLED,
                    rules=(),
                ),
            ],
        ),
    )
    lines_b = write(
        state,
        verbosity=1,
        constraints=[("app:A", "u"), ("app:A", "r")],
        oracle=[OracleRecord("m_kill", "changed")],
        **{"--clastogen-fail-under": 50.0},
    )
    assert any("[m_surv]" in line and "passed in a/t.py::test_same" in line for line in lines_b)
    assert any("Assert:" in line for line in lines_b)
    assert any("behavior changed" in line and "LLR=+2.50" in line for line in lines_b)
    assert "test_same gave no verdict on 1 mutant(s): boom" in lines_b
    assert (
        lines_b[lines_b.index("    Assert: The agent obeys the rule for an input that needs the rule.") - 1]
        == "    - x"
    )
    assert any("1 survived:" in line for line in lines_b)
    assert any("1 inconclusive:" in line and "alpha is divided" not in line for line in lines_b)
    assert any(line.startswith("Calls:") for line in lines_b)
    assert any(line.startswith("Behavior-changing mutants killed:") for line in lines_b)
    assert any(line.startswith("By operator:") for line in lines_b)
    assert any(line.startswith("Constraint Coverage:") for line in lines_b)
    assert any("Custom mutants that match no single sentence" in line and "stray custom" in line for line in lines_b)
    assert not any("Untested: raise max_mutants" in line for line in lines_b)
    assert lines_b[-1] == "="

    state.records.executions.append(
        MutantExecution(
            test_id="a/t.py::test_same",
            target="app:A",
            mutant_id="a_inc",
            description="d",
            operator_name="op",
            original_snippet="x",
            mutated_snippet="",
            status=MutantStatus.INCONCLUSIVE,
            rules=("x",),
        )
    )
    lines_a = write(state, **{"--clastogen-fail-under": 90.0})
    assert not any("KILLED" in line or line.startswith(("Calls:", "By operator:")) for line in lines_a)
    assert any("With 12 tests on one target, alpha is divided by 12" in line for line in lines_a)


@given(st.integers(1, 1000), st.booleans())
def test_killing_test_and_body_error_advice(index: int, baseline: bool) -> None:
    killer = f"test_killer_{index}"
    killed = replace(_execution(MutantStatus.KILLED), test_id=f"t.py::{killer}")
    error = replace(
        _execution(MutantStatus.ERROR),
        mutant_id="m2",
        error="baseline: reworded" if baseline else "reworded",
        error_kind=ErrorKind.TEST_BODY,
    )
    lines = write(ClastogenPluginState(records=Records(executions=[killed, error])), verbosity=1)
    assert any("KILLED" in line and f"by {killer}" in line for line in lines)
    assert any("bad reply" in line and "pytest.fail" in line for line in lines)


def test_the_edit_is_shown_whole_and_only_a_long_deletion_is_cut() -> None:
    long_rule = "never " + "x" * 300
    edit = replace(_execution(MutantStatus.SURVIVED), original_snippet=long_rule, mutated_snippet=f"{long_rule}\n  END")
    deletion = replace(_execution(MutantStatus.SURVIVED), mutant_id="m2", original_snippet=long_rule)
    lines = write(ClastogenPluginState(records=Records(executions=[edit, deletion])))
    assert f"    - {long_rule}" in lines
    assert f"    + {long_rule} END" in lines
    assert f"    - {long_rule[:199]}…" in lines
    assert not any(line.startswith("    + ") and "END" not in line for line in lines)


def test_score_colour_follows_the_threshold() -> None:
    survived = ClastogenPluginState(records=Records(executions=[_execution(MutantStatus.SURVIVED)]))
    killed = ClastogenPluginState(records=Records(executions=[_execution(MutantStatus.KILLED)]))
    unscored = ClastogenPluginState(records=Records(executions=[_execution(MutantStatus.SKIPPED)]))
    for state, fail_under, green, red in (
        (killed, None, True, False),
        (survived, None, False, True),
        (unscored, None, False, False),
        (survived, 0.0, True, False),
        (unscored, 50.0, False, True),
    ):
        reporter = Reporter(**{"--clastogen-fail-under": fail_under})
        terminal.write(reporter, state, summarize(state.records.executions))
        (markup,) = [markup for line, markup in reporter.marked if line.startswith("Mutation Score")]
        assert (markup["green"], markup["red"]) == (green, red), (state.records.executions[0].status, fail_under)
