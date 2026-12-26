from __future__ import annotations

import json
from unittest.mock import Mock, patch

import pytest
from pytest_check import check

from clastogen.core.exceptions import TrialError, TrialSkipped
from clastogen.execution import trial
from clastogen.execution.trial import expected_to_fail, run_trial, soft_failed

AGENT = 'PROMPT = "You must never approve refunds over $50. You must always verify identity."\n'


def test_soft_failure_during_fixture_reset_is_trial_error_not_mutant_kill(pytester: pytest.Pytester) -> None:
    for phase in ("setup", "teardown"):
        if phase == "setup":
            fixture_code = """
@pytest.fixture
def resource():
    setups.append(1)
    if len(setups) > 1:
        check.equal(1, 2)
    return len(setups)
"""
        else:
            fixture_code = """
@pytest.fixture
def resource():
    setups.append(1)
    yield len(setups)
    check.equal(1, 2)
"""
        mod_name = f"test_soft_fixture_{phase}"
        pytester.makepyfile(
            **{
                f"agent_{phase}": AGENT,
                mod_name: f"""
import pytest, agent_{phase} as agent
from pytest_check import check

setups = []
body_runs = []
{fixture_code}
@pytest.mark.clastogen(target="agent_{phase}:PROMPT", max_mutants=2, p0=0.90)
def test_soft_in_fixture(resource):
    body_runs.append(resource)
    assert len(agent.PROMPT) > 0
""",
            }
        )
        json_out = pytester.path / f"out_{phase}.json"
        result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}", f"{mod_name}.py")

        check.is_in("1 passed", result.stdout.str(), f"phase={phase}")
        data = json.loads(json_out.read_text(encoding="utf-8"))
        assert data["results"], f"phase={phase}: {result.stdout.str()}"
        for r in data["results"]:
            check.equal(r["status"], "ERROR", f"phase={phase}")
            check.equal(r["error"], "fixture reset failed: soft failure", f"phase={phase}")

    body_calls = 0
    item = pytester.getitem(
        """
import pytest
from pytest_check import check

calls = 0

@pytest.fixture
def bad_fixture():
    global calls
    calls += 1
    if calls > 1:
        check.equal("a", "b")
    return calls

def test_func(bad_fixture):
    pass
"""
    )
    item.session._setupstate.setup(item)
    try:
        orig_runtest = item.runtest

        def tracked_runtest() -> None:
            nonlocal body_calls
            body_calls += 1
            orig_runtest()

        item.runtest = tracked_runtest

        with pytest.raises(TrialError, match="fixture reset failed: soft failure"):
            run_trial(item)

        assert body_calls == 0
        assert soft_failed(item.config) is False
    finally:
        item.session._setupstate.teardown_exact(None)


def test_expected_to_fail_soft_failed_and_trial_error_guards() -> None:
    # expected_to_fail returns False when skipping plugin is absent or --runxfail is active.
    for has_skipping, runxfail in ((False, False), (True, True), (False, True)):
        item = Mock()
        item.config.pluginmanager.hasplugin.return_value = has_skipping
        item.config.getoption.return_value = runxfail
        with patch.object(trial, "evaluate_xfail_marks") as eval_xfail:
            assert expected_to_fail(item) is False, f"has_skipping={has_skipping}, runxfail={runxfail}"
            eval_xfail.assert_not_called()

    # soft_failed requires a registered plugin with readable any_failures().
    for registered, readable, clear in (
        (False, True, True),
        (True, False, True),
        (True, True, False),
        (True, True, True),
    ):
        config = Mock()
        config.pluginmanager.is_registered.return_value = registered
        log = Mock()
        if not readable:
            log.any_failures = None
        with patch.dict("sys.modules", {"pytest_check.plugin": Mock(), "pytest_check.check_log": log}):
            assert soft_failed(config, clear=clear) == (registered and readable)
        assert log.clear_failures.called == (registered and readable and clear)

    # Error messages are redacted, xfail skips, and assertion-only ExceptionGroups fail cleanly.
    item = Mock()
    with patch.object(trial, "_reset_function_fixtures"), patch.object(trial, "soft_failed", return_value=False):
        item.runtest.side_effect = ValueError("private-secret")
        with pytest.raises(TrialError) as error:
            run_trial(item)
        assert "private-" not in str(error.value)
        item.runtest.side_effect = pytest.xfail.Exception("private-secret")
        with pytest.raises(TrialSkipped):
            run_trial(item)
        item.runtest.side_effect = ExceptionGroup("private-secret", [AssertionError("a"), AssertionError("b")])
        assert run_trial(item) is False
