from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from hypothesis import given
from hypothesis import strategies as st

from clastogen.core.config import ClastogenPluginState
from clastogen.core.models import CUSTOM_OPERATOR, ErrorKind, MutantExecution, MutantStatus, OracleRecord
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
        rules=("x",),
    )


def test_write_summary_mutants_warnings_thresholds_and_lines() -> None:
    state = ClastogenPluginState(
        marked_tests_count=1,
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
    )
    lines_b = _write(
        state,
        verbosity=1,
        constraints=[("app:A", "u"), ("app:A", "r")],
        oracle=[OracleRecord("m_kill", "changed")],
        **{"--clastogen-fail-under": 50.0},
    )
    assert any("[m_surv]" in line and "passed in a/t.py::test_same" in line for line in lines_b)
    assert any("Assert:" in line for line in lines_b)
    assert any("behavior changed" in line and "LLR=+2.50" in line for line in lines_b)
    assert any("1 mutant(s) had errors in other tests." in line for line in lines_b)
    assert any("1 survived:" in line for line in lines_b)
    assert any("1 inconclusive:" in line and "alpha is divided" not in line for line in lines_b)
    assert any(line.startswith("Calls:") for line in lines_b)
    assert any(line.startswith("Behavior-changing mutants killed:") for line in lines_b)
    assert any(line.startswith("By operator:") for line in lines_b)
    assert any(line.startswith("Constraint Coverage:") for line in lines_b)
    assert any("Custom mutants that match no single sentence" in line and "stray custom" in line for line in lines_b)
    assert not any("Untested: raise max_mutants" in line for line in lines_b)
    assert lines_b[-1] == "="

    state.executions.append(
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
    lines_a = _write(state, **{"--clastogen-fail-under": 90.0})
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
    lines = _write(ClastogenPluginState(executions=[killed, error]))
    assert any("KILLED" in line and f"by {killer}" in line for line in lines)
    assert any("bad reply" in line and "pytest.fail" in line for line in lines)
