from __future__ import annotations

import itertools
import random
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from clastogen.core.models import MutantExecution, MutantStatus, MutationSummary
from clastogen.reporting.format import calls_line, score_line
from clastogen.reporting.scoring import below_threshold, score_interval, summarize


def _exec(mutant_id: str, status: MutantStatus, test_id: str = "t::a") -> MutantExecution:
    return MutantExecution(
        test_id=test_id,
        target="app:P",
        mutant_id=mutant_id,
        description="d",
        operator_name="op",
        original_snippet="rule",
        mutated_snippet="RULE",
        status=status,
        sample_count=3,
        llr=0.5,
        rules=("rule",),
    )


PRECEDENCE = [
    MutantStatus.KILLED,
    MutantStatus.SURVIVED,
    MutantStatus.INCONCLUSIVE,
    MutantStatus.ERROR,
    MutantStatus.SKIPPED,
    MutantStatus.UNMEASURED,
    MutantStatus.SUPPRESSED,
]


def test_precedence_and_status_tables() -> None:
    from clastogen.reporting import format as fmt
    from clastogen.reporting import html, scoring, terminal

    for strong, weak in itertools.pairwise(PRECEDENCE):
        for records in ([_exec("m1", strong), _exec("m1", weak)], [_exec("m1", weak), _exec("m1", strong)]):
            summary = summarize(records)
            assert [r.status for r in summary.results] == [strong], (strong, weak)
            assert summary.counts[strong] == 1
            assert summary.counts[weak] == 0

    tables = {
        "STATUS_LABELS": fmt.STATUS_LABELS,
        "_COLORS": html._COLORS,
        "_STATUS_MARKUP": terminal._STATUS_MARKUP,
        "_RANK": scoring._RANK,
    }
    missing = {name: set(MutantStatus) - set(table) for name, table in tables.items()}
    assert {name: gone for name, gone in missing.items() if gone} == {}
    assert len(scoring._PRECEDENCE) == len(MutantStatus)
    assert list(fmt.STATUS_LABELS) == [
        MutantStatus.SURVIVED,
        MutantStatus.INCONCLUSIVE,
        MutantStatus.ERROR,
        MutantStatus.KILLED,
        MutantStatus.SKIPPED,
        MutantStatus.UNMEASURED,
        MutantStatus.SUPPRESSED,
    ]


def test_score_formula_interval_line_and_threshold() -> None:
    mixed = summarize(
        [
            _exec("a", MutantStatus.KILLED),
            _exec("b", MutantStatus.KILLED),
            _exec("c", MutantStatus.SURVIVED),
            _exec("d", MutantStatus.INCONCLUSIVE),
            _exec("e", MutantStatus.ERROR),
            _exec("f", MutantStatus.SKIPPED),
            _exec("g", MutantStatus.SUPPRESSED),
        ]
    )
    assert mixed.total == 7
    assert mixed.score == pytest.approx(50.0)
    assert not below_threshold(mixed, 50.0)
    assert below_threshold(mixed, 60.0)

    for status in (MutantStatus.ERROR, MutantStatus.SKIPPED, MutantStatus.SUPPRESSED):
        unscored = summarize([_exec("a", status)])
        assert unscored.score is None
        assert score_interval(unscored) is None
        assert below_threshold(unscored, 0.1)
        assert not below_threshold(unscored, 0.0)
    assert summarize([]).score is None
    assert "Wilson 95% CI" not in score_line(summarize([_exec("a", MutantStatus.ERROR)]))

    five = summarize([_exec(m, MutantStatus.KILLED) for m in "abc"] + [_exec(m, MutantStatus.SURVIVED) for m in "de"])
    assert score_interval(five) == pytest.approx((23.07, 88.23), abs=0.01)

    unscored_summary = summarize(
        [_exec("a", MutantStatus.KILLED), _exec("b", MutantStatus.UNMEASURED), _exec("c", MutantStatus.ERROR)]
    )
    assert "; not scored: 1 error, 1 unmeasured)" in score_line(unscored_summary)


def test_calls_accounting_and_calls_line() -> None:
    multi = summarize(
        [
            replace(_exec("m1", MutantStatus.SURVIVED, "t::a"), sample_count=6, fixed_n=18),
            replace(_exec("m1", MutantStatus.SURVIVED, "t::b"), sample_count=6, fixed_n=18),
            replace(_exec("m2", MutantStatus.KILLED), sample_count=2, fixed_n=18),
        ]
    )
    assert (multi.total, multi.calls, multi.fixed_calls) == (2, 14, 54)

    unrun = summarize([replace(_exec("m1", MutantStatus.ERROR), sample_count=None, llr=None)])
    assert (unrun.calls, unrun.fixed_calls) == (0, 0)
    assert calls_line(unrun) is None

    floor = summarize(
        [
            replace(_exec("m1", MutantStatus.INCONCLUSIVE), sample_count=30, fixed_n=None),
            replace(_exec("m2", MutantStatus.KILLED), sample_count=4, fixed_n=18),
        ]
    )
    assert (floor.calls, floor.fixed_calls) == (34, 2018)

    assert (
        calls_line(MutationSummary(results=(), counts={}, score=None, calls=30, fixed_calls=112))
        == "Calls: 30 (a fixed-N test with the same error rates needs 112: 73% fewer)"
    )
    assert (
        calls_line(MutationSummary(results=(), counts={}, score=None, calls=9, fixed_calls=10))
        == "Calls: 9 (a fixed-N test with the same error rates needs 10: 10% fewer)"
    )
    for calls in (18, 25):
        line = calls_line(MutationSummary(results=(), counts={}, score=None, calls=calls, fixed_calls=18))
        assert line is not None
        assert line.endswith("18: no saving)"), calls


executions = st.builds(
    MutantExecution,
    test_id=st.sampled_from(["t::a", "t::b", "t::c"]),
    target=st.sampled_from(["app:P", "app:Q"]),
    mutant_id=st.sampled_from(["m1", "m2", "m3", "m4"]),
    description=st.sampled_from(["x", "y"]),
    status=st.sampled_from(list(MutantStatus)),
    sample_count=st.integers(min_value=0, max_value=20),
    llr=st.floats(min_value=-10, max_value=10, allow_nan=False),
)


@given(
    st.lists(executions, max_size=12, unique_by=lambda r: (r.mutant_id, r.test_id)),
    st.randoms(use_true_random=False),
)
def test_summarize_is_invariant_under_permutation(records: list[MutantExecution], rnd: random.Random) -> None:
    shuffled = list(records)
    rnd.shuffle(shuffled)
    assert summarize(shuffled) == summarize(records)


@given(st.lists(st.tuples(st.integers(1, 50), st.integers(1, 100)), min_size=1, max_size=20))
def test_savings_floor_includes_every_execution(samples: list[tuple[int, int]]) -> None:
    records = [
        replace(_exec("m", MutantStatus.SURVIVED, str(i)), sample_count=n, fixed_n=f)
        for i, (n, f) in enumerate(samples)
    ]
    summary = summarize(records)
    calls = sum(n for n, _ in samples)
    fixed = sum(f for _, f in samples)
    assert (summary.calls, summary.fixed_calls) == (calls, fixed)
    line = calls_line(summary)
    assert line is not None
    if calls >= fixed:
        assert "no saving" in line
    else:
        percent = int(line.split(": ")[-1].split("%")[0])
        assert percent * fixed <= 100 * (fixed - calls) < (percent + 1) * fixed


@given(st.lists(st.tuples(st.sampled_from(list(MutantStatus)), st.integers(0, 5)), max_size=50))
def test_rule_index_matches_measured_executions(rows: list[tuple[MutantStatus, int]]) -> None:
    records = [replace(_exec(str(i), status, str(i)), rules=(str(rule),) * 2) for i, (status, rule) in enumerate(rows)]
    summary = summarize(records, [("app:P", str(i)) for i in range(6)])
    for i, coverage in enumerate(summary.rules):
        hits = [r for r in records if str(i) in r.rules and r.status in PRECEDENCE[:3]]
        killers = [r.test_id for r in hits if r.status == MutantStatus.KILLED]
        assert (coverage.mutants, coverage.killed, coverage.killed_by) == (
            len(hits),
            len(killers),
            min(killers, default=None),
        )
