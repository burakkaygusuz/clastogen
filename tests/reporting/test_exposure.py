from __future__ import annotations

import itertools
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from clastogen.core.models import Behavior, MutantExecution, MutantStatus, OracleRecord
from clastogen.reporting.format import behavior_label, coverage_line, exposure_line, operator_line
from clastogen.reporting.scoring import execution_warning, exposure, operator_rates, summarize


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


def test_execution_warning_operator_rates_and_coverage() -> None:
    def run(mutant_id: str, op: str, rule: str, status: MutantStatus) -> MutantExecution:
        return replace(_exec(mutant_id, status), operator_name=op, original_snippet=rule, rules=(rule,))

    summary = summarize(
        [
            run("a", "weaken_modal", "r1", MutantStatus.KILLED),
            run("b", "delete_constraint", "r1", MutantStatus.SURVIVED),
            run("c", "delete_constraint", "r2", MutantStatus.SURVIVED),
            run("d", "delete_constraint", "r3", MutantStatus.SUPPRESSED),
        ],
        [("app:P", rule) for rule in ("r1", "r2", "r3", "r4")],
    )
    assert operator_rates(summary) == {"delete_constraint": (0, 2), "weaken_modal": (1, 1)}
    assert operator_line(summary) == "By operator: delete_constraint 0/2 (0%), weaken_modal 1/1 (100%)"
    assert (summary.constraints_killed, summary.constraints_survived, summary.untested) == (1, 1, ("r3", "r4"))
    assert coverage_line(summary) == (
        "Constraint Coverage: 1 of 4 constraints killed (25.0%); 1 survived or inconclusive, 2 untested"
    )
    assert operator_line(summarize([])) is None
    assert coverage_line(summarize([])) is None

    no_err = [_exec("m1", MutantStatus.KILLED)]
    assert execution_warning(summarize(no_err).results, no_err) is None
    only_err = [_exec("m1", MutantStatus.ERROR)]
    assert execution_warning(summarize(only_err).results, only_err) is None
    hidden_err = [_exec("m1", MutantStatus.KILLED, "t::a"), _exec("m1", MutantStatus.ERROR, "t::b")]
    warning = execution_warning(summarize(hidden_err).results, hidden_err)
    assert warning is not None
    assert warning.startswith("1 mutant(s) had errors in other tests.")


def test_behavior_precedence_and_dropping_unmatched() -> None:
    for order in itertools.permutations(("no_change_found", "suspected", "changed")):
        summary = summarize([_exec("m1", MutantStatus.SURVIVED)], oracle=[OracleRecord("m1", x) for x in order])
        assert summary.behavior == {"m1": "changed"}, order

    pair = summarize(
        [_exec("m1", MutantStatus.SURVIVED)],
        oracle=[OracleRecord("m1", "no_change_found"), OracleRecord("m1", "suspected")],
    )
    assert pair.behavior == {"m1": "suspected"}

    dropped = summarize(
        [_exec("a", MutantStatus.KILLED)], oracle=[OracleRecord("a", "changed"), OracleRecord("gone", "changed")]
    )
    assert dropped.behavior == {"a": "changed"}


def test_exposure_quadrants_and_lines() -> None:
    summary = summarize(
        [
            _exec("caught", MutantStatus.KILLED),
            _exec("blind", MutantStatus.SURVIVED),
            _exec("unsure", MutantStatus.INCONCLUSIVE),
            _exec("false", MutantStatus.KILLED),
            _exec("calm", MutantStatus.SURVIVED),
            _exec("none", MutantStatus.KILLED),
            _exec("err", MutantStatus.ERROR),
            _exec("sus_killed", MutantStatus.KILLED),
            _exec("sus_alive", MutantStatus.SURVIVED),
        ],
        oracle=[
            OracleRecord("caught", "changed"),
            OracleRecord("blind", "changed"),
            OracleRecord("unsure", "changed"),
            OracleRecord("false", "no_change_found"),
            OracleRecord("calm", "no_change_found"),
            OracleRecord("err", "changed"),
            OracleRecord("sus_killed", "suspected"),
            OracleRecord("sus_alive", "suspected"),
        ],
    )
    counts = exposure(summary)
    assert counts is not None
    assert {k: v for k, v in counts.items() if k != "exposure_percent"} == {
        "caught": 1,
        "blind_spots": 2,
        "no_change_found": 1,
        "false_kills": 1,
        "suspected": 2,
        "unlabelled": 1,
    }
    assert counts["exposure_percent"] == pytest.approx(100 / 3)
    assert exposure_line(summary) == (
        "Behavior-changing mutants killed: 1 of 3 (33.3%); defects: 2 blind spots, 1 killed without a behavior "
        "change; not proven: 1 survived with no behavior change found (no proof of equivalence), "
        "1 unlabelled (no probe measured them); suspected: 2 (a drop of delta is not ruled out)"
    )
    assert behavior_label(summary, "caught") == "behavior changed"
    assert behavior_label(summary, "sus_alive") == "behavior suspected"
    assert behavior_label(summary, "calm") == "no behavior change found"
    assert behavior_label(summary, "none") is None

    assert exposure_line(summarize([_exec("m1", MutantStatus.KILLED)])) is None

    unchanged = summarize([_exec("m1", MutantStatus.SURVIVED)], oracle=[OracleRecord("m1", "no_change_found")])
    unchanged_counts = exposure(unchanged)
    assert unchanged_counts is not None
    assert unchanged_counts["exposure_percent"] is None
    assert "N/A (no mutant changed behavior)" in str(exposure_line(unchanged))


@given(st.lists(st.sampled_from(["no_change_found", "suspected", "changed"]), min_size=1, max_size=20))
def test_survivors_keep_strongest_probe_label(labels: list[Behavior]) -> None:
    probes = [OracleRecord("m", label) for label in labels]
    summary = summarize([_exec("m", MutantStatus.SURVIVED)], oracle=probes)
    assert summary.behavior["m"] == next(
        label for label in ("changed", "suspected", "no_change_found") if label in labels
    )
    counts = exposure(summary)
    assert counts
    assert counts["blind_spots"] == int("changed" in labels)
