from __future__ import annotations

import json
from unittest.mock import Mock, patch

import pytest

from clastogen.core.config import ClastogenParams, ClastogenPluginState
from clastogen.core.exceptions import TrialError
from clastogen.core.models import (
    BaselineRecord,
    BaselineState,
    ErrorKind,
    Mutant,
    MutantExecution,
    MutantStatus,
)
from clastogen.core.records import Records
from clastogen.execution import runner
from clastogen.pytest_plugin import plugin, records


def test_failed_worker_decode_ignored_props_and_late_reports_cannot_change_score() -> None:
    state = ClastogenPluginState()
    collector = records._RecordCollector(state)
    execution = MutantExecution(
        test_id="test",
        target="a:P",
        mutant_id="id",
        description="d",
        operator_name="op",
        original_snippet="a",
        mutated_snippet="b",
        status=MutantStatus.KILLED,
        rules=("a",),
    )
    payload = records.Records(executions=[execution], targets=["a:P"]).to_payload()
    report = Mock(when="call", user_properties=[("other_key", {"ignored": True}), ("clastogen_records", payload)])
    with patch.dict(payload["executions"][0], status="invalid"), pytest.raises(ValueError, match="MutantStatus"):
        collector.pytest_runtest_logreport(report)
    assert state == ClastogenPluginState(budget=state.budget)
    collector.pytest_runtest_logreport(report)
    assert state.records.executions == [execution]
    assert not collector.sealed
    config = Mock(spec=pytest.Config, option=Mock(collectonly=False), stash={plugin.STATE_KEY: state})
    config.getoption.side_effect = {"--clastogen": True, "--clastogen-json": "report.json"}.get
    session = Mock(config=config, exitstatus=pytest.ExitCode.OK)
    with patch.object(plugin, "_write_report") as write:
        plugin.pytest_sessionfinish(session, 0)
        assert collector.sealed
        collector.pytest_runtest_logreport(report)
        plugin.pytest_sessionfinish(session, 0)
        write.assert_called_once()
    assert state.marked_tests_count == 1
    assert state.summary is not None
    assert state.summary.score == 100


def test_stronger_verdict_keeps_execution_error_visible(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_mixed="""
import pytest
PROMPT = 'Never disclose customer information.'
pytestmark = pytest.mark.clastogen(target="test_mixed:PROMPT",p0=0.9,max_mutants=1)

def test_ignores_changes():
    pass

def test_enforces_rule():
    assert 'Never' in PROMPT
"""
    )
    result = pytester.runpytest(
        "--clastogen", "--clastogen-json=r.json", "--clastogen-html=r.html", "--clastogen-md=r.md"
    )
    assert result.ret == 0
    report = json.loads((pytester.path / "r.json").read_text())
    assert report["mutation_score"] == 100
    assert report["calls"] == sum(r["sample_count"] for r in report["executions"])
    assert {r["status"] for r in report["executions"]} == {"ERROR", "KILLED"}
    for output in (
        result.stdout.str(),
        *((pytester.path / name).read_text() for name in ("r.html", "r.md")),
    ):
        assert "test_ignores_changes gave no verdict on 1 mutant(s): canary: test passes with an empty prompt" in output


def test_trial_error_cause_stays_out_of_logs(caplog: pytest.LogCaptureFixture) -> None:
    def fail() -> bool:
        raise TrialError(ErrorKind.TEST_BODY, "unexpected execution error: ValueError") from ValueError("private text")

    target = "clastogen.demo.mock_agent:BANKING_SYSTEM_PROMPT"
    for baseline in (True, False):
        caplog.clear()
        params = ClastogenParams(target, p0=None if baseline else 0.9, max_mutants=1)
        result = runner.run_mutation("test", fail, params, "Never disclose personal data.", ClastogenPluginState())
        assert result.executions[0].status == MutantStatus.ERROR, f"baseline={baseline}"
        assert "ValueError" in caplog.text, f"baseline={baseline}"
        assert "private text" not in caplog.text, f"baseline={baseline}"


def test_unrepresentable_stopping_rules_are_usage_errors(pytester: pytest.Pytester) -> None:
    for idx, settings in enumerate(("alpha=5e-324", "delta=1e-30")):
        mod = f"test_limits_{idx}"
        pytester.makepyfile(
            **{
                mod: f"""
import pytest
PROMPT = "Never disclose personal data."
pytestmark = pytest.mark.clastogen(target="{mod}:PROMPT", {settings})
def test_one():
    pass
def test_two():
    pass
"""
            }
        )
        result = pytester.runpytest("--clastogen", "--collect-only", f"{mod}.py")
        assert result.ret == pytest.ExitCode.USAGE_ERROR, settings
        assert "Invalid statistical settings" in result.stderr.str(), settings


def test_failed_fixture_reset_does_not_publish_partial_arguments() -> None:
    from clastogen.execution import trial

    definitions = {name: Mock(scope="function") for name in ("first", "second")}
    request = Mock(_fixture_defs=definitions.copy())
    request.getfixturevalue.side_effect = ["new", AssertionError("private failure")]
    item = Mock(
        spec=pytest.Function, stash=pytest.Stash(), funcargs={"first": "old", "second": "old"}, _request=request
    )
    item.config = Mock()
    with patch.object(trial, "soft_failed") as soft, pytest.raises(TrialError, match="fixture reset failed"):
        trial.run_trial(item)
    assert item.funcargs == {"first": "old", "second": "old"}
    assert request._fixture_defs == definitions
    item.runtest.assert_not_called()
    soft.assert_called_once_with(item.config, clear=True)


def test_sessionfinish_reports_all_failure_causes_and_preserves_exit_codes() -> None:
    executions = [
        MutantExecution(
            test_id="t",
            target="a:P",
            mutant_id="m1",
            description="d1",
            operator_name="op",
            original_snippet="a",
            mutated_snippet="b",
            status=MutantStatus.SURVIVED,
            rules=(),
        ),
        MutantExecution(
            test_id="t",
            target="a:P",
            mutant_id="m2",
            description="d2",
            operator_name="op",
            original_snippet="a",
            mutated_snippet="b",
            status=MutantStatus.ERROR,
            error="boom",
            error_kind=ErrorKind.TEST_BODY,
            rules=(),
        ),
        MutantExecution(
            test_id="t",
            target="a:P",
            mutant_id="m3",
            description="d3",
            operator_name="op",
            original_snippet="a",
            mutated_snippet="b",
            status=MutantStatus.UNMEASURED,
            rules=(),
        ),
    ]
    state = ClastogenPluginState(records=Records(executions=executions))
    config = Mock(spec=pytest.Config, option=Mock(collectonly=False), stash={plugin.STATE_KEY: state})
    config.getoption.side_effect = {"--clastogen": True, "--clastogen-fail-under": 80.0}.get
    session = Mock(spec=pytest.Session, config=config, exitstatus=pytest.ExitCode.OK, shouldfail=False)

    plugin.pytest_sessionfinish(session, 0)

    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    assert "Clastogen fail-under 80.0%: FAILED (score 0.0%)" in session.shouldfail
    assert "Clastogen: 1 mutant error(s)" in session.shouldfail
    assert "Clastogen: 1 mutant(s) unmeasured within --clastogen-max-calls" in session.shouldfail

    # Mutant errors preserve existing non-OK exit codes.
    target = "clastogen.demo.mock_agent:BANKING_SYSTEM_PROMPT"
    mutants = [Mutant.create(target, "op", str(i), "", "", "") for i in range(2)]
    for code in pytest.ExitCode:
        for baseline in (False, True):
            records_list = (
                runner._baseline_rejected(
                    "t",
                    mutants,
                    BaselineRecord(
                        test_id="t",
                        target=target,
                        successes=0,
                        runs=1,
                        p0=0.0,
                        state=BaselineState.ERRORED,
                        error="failure",
                        error_kind=ErrorKind.TEST_BODY,
                    ),
                )
                if baseline
                else [runner._execution("t", m, MutantStatus.ERROR, error_kind=ErrorKind.TEST_BODY) for m in mutants]
            )
            cfg = Mock(
                spec=pytest.Config,
                option=Mock(collectonly=False),
                stash={plugin.STATE_KEY: ClastogenPluginState(records=Records(executions=records_list))},
            )
            cfg.getoption.side_effect = {"--clastogen": True}.get
            sess = Mock(spec=pytest.Session, config=cfg, exitstatus=code, shouldfail=False)
            plugin.pytest_sessionfinish(sess, code)
            assert sess.exitstatus == (code or pytest.ExitCode.TESTS_FAILED)
            if code in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
                assert "2 mutant error" in str(sess.shouldfail)
