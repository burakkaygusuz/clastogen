from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
from pytest_check import check

from clastogen.core.exceptions import TrialError
from clastogen.execution.trial import run_trial, soft_failed
from tests.plugin.helpers import AGENT


def test_pytest_outcomes_and_system_exit_are_contained_per_mutant(pytester: pytest.Pytester) -> None:
    for idx, (action, status) in enumerate(
        (("pytest.skip('no resource')", "SKIPPED"), ("pytest.fail('no resource')", "ERROR"))
    ):
        agent_mod = f"agent_out_{idx}"
        test_mod = f"test_outcome_{idx}"
        pytester.makepyfile(
            **{
                agent_mod: AGENT,
                test_mod: f"""
import pytest, {agent_mod} as agent

setups = []

@pytest.fixture
def resource():
    setups.append(1)
    if len(setups) > 1:
        {action}
    return 1

@pytest.mark.clastogen(target="{agent_mod}:PROMPT", max_mutants=2, p0=0.90)
def test_uses_resource(resource):
    assert len(agent.PROMPT) > 0
""",
            }
        )
        json_out = pytester.path / f"out_outcome_{idx}.json"
        result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}", f"{test_mod}.py")
        result.assert_outcomes(passed=1)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        assert {r["status"] for r in data["results"]} == {status}, f"{action}: {result.stdout.str()}"

    for where, error in (
        ("body", "unexpected execution error: SystemExit"),
        ("fixture", "fixture reset failed: SystemExit"),
    ):
        agent_mod = f"agent_exit_{where}"
        test_mod = f"test_exit_{where}"
        pytester.makepyfile(
            **{
                agent_mod: AGENT,
                test_mod: f"""
import sys, pytest, {agent_mod} as agent

calls = {{"fixture": 0, "body": 0}}

def maybe_exit(where):
    calls[where] += 1
    if calls[where] > 1 and where == {where!r}:
        sys.exit(2)

@pytest.fixture
def resource():
    maybe_exit("fixture")

@pytest.mark.clastogen(target="{agent_mod}:PROMPT", max_mutants=1, p0=0.90)
def test_exits(resource):
    maybe_exit("body")
""",
            }
        )
        json_out = pytester.path / f"out_exit_{where}.json"
        result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}", f"{test_mod}.py")
        result.assert_outcomes(passed=1)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        (mutant,) = data["results"]
        assert (mutant["status"], mutant["error"]) == ("ERROR", error), f"{where}: {result.stdout.str()}"


def test_caplog_isolation_and_unittest_testcase_error(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_caplog="""
import logging, pytest, agent

@pytest.fixture
def noisy():
    logging.getLogger().warning("setup")
    yield
    logging.getLogger().warning("teardown")

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=1, p0=0.90)
def test_logs_once(noisy, caplog):
    assert agent.PROMPT
    assert "leaked" not in caplog.text
    logging.getLogger().warning("leaked")
    assert [r.getMessage() for r in caplog.records] == ["leaked"]
""",
        test_case="""
import unittest, agent
import pytest

class TestPrompt(unittest.TestCase):
    @pytest.mark.clastogen(target="agent:PROMPT", max_mutants=1, p0=0.90)
    def test_prompt(self):
        self.assertIn("never approve", agent.PROMPT)
""",
    )
    caplog_out = pytester.path / "caplog.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={caplog_out}", "test_caplog.py")
    result.assert_outcomes(passed=1)
    assert {r["status"] for r in json.loads(caplog_out.read_text(encoding="utf-8"))["results"]} == {"SURVIVED"}

    case_out = pytester.path / "case.json"
    pytester.runpytest("--clastogen", f"--clastogen-json={case_out}", "test_case.py")
    assert {r["status"] for r in json.loads(case_out.read_text(encoding="utf-8"))["results"]} == {"ERROR"}


def test_pytest_exit_in_fixture_reset_stops_the_session(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_exit="""
import pytest, agent

setups = []

@pytest.fixture
def resource():
    setups.append(1)
    if len(setups) > 1:
        pytest.exit("abort requested")

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=1, p0=0.90)
def test_uses_resource(resource):
    assert len(agent.PROMPT) > 0
""",
    )
    result = pytester.runpytest("--clastogen")

    assert result.ret == pytest.ExitCode.INTERRUPTED, result.stdout.str()
    assert "abort requested" in result.stdout.str()


def test_soft_failures_and_inactive_pytest_check(
    pytester: pytest.Pytester,
    subprocess_env: None,
    monkeypatch: pytest.MonkeyPatch,
    pytestconfig: pytest.Config,
) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_soft="""
import pytest, agent
from pytest_check import check

LENGTH = len(agent.PROMPT)

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, p0=0.90)
def test_soft():
    check.equal(len(agent.PROMPT), LENGTH)
""",
        test_soft_raise="""
import pytest, agent
from pytest_check import check

LENGTH = len(agent.PROMPT)

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, p0=0.90)
def test_soft_raise():
    check.equal(len(agent.PROMPT), LENGTH)
    if len(agent.PROMPT) != LENGTH:
        raise ValueError("boom")
""",
        test_stale="""
import pytest, agent
from pytest_check import check

def test_soft_unmarked():
    check.equal(1, 2)

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, p0=0.90)
def test_marked():
    assert agent.PROMPT
""",
    )
    soft_out = pytester.path / "soft.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={soft_out}", "test_soft.py")
    check.equal({r["status"] for r in json.loads(soft_out.read_text(encoding="utf-8"))["results"]}, {"KILLED"})
    result.assert_outcomes(passed=1)

    raise_out = pytester.path / "raise.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={raise_out}", "test_soft_raise.py")
    check.equal({r["status"] for r in json.loads(raise_out.read_text(encoding="utf-8"))["results"]}, {"ERROR"})
    check.is_in("1 passed", result.stdout.str())

    stale_out = pytester.path / "stale.json"
    pytester.runpytest_subprocess("--clastogen", f"--clastogen-json={stale_out}", "-p", "no:check", "test_stale.py")
    assert len(json.loads(stale_out.read_text(encoding="utf-8"))["results"]) == 2

    monkeypatch.setitem(sys.modules, "pytest_check.check_log", SimpleNamespace())
    assert soft_failed(pytestconfig, clear=True) is False


def test_a_marked_test_with_the_subtests_fixture_is_a_usage_error(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_sub="""
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, p0=0.90)
def test_sub(subtests):
    open("ran.txt", "w").close()
    with subtests.test("length"):
        assert len(agent.PROMPT) > 0
""",
    )
    result = pytester.runpytest("--clastogen")

    result.stdout.fnmatch_lines(["*uses the subtests fixture*"])
    assert not (pytester.path / "ran.txt").exists()


def test_exception_group_trials(pytester: pytest.Pytester) -> None:
    assertions_only, mixed = pytester.getitems(
        "def test_a():\n    raise ExceptionGroup('g', [AssertionError('a')])\n"
        "def test_b():\n    raise ExceptionGroup('g', [AssertionError('a'), ValueError('b')])\n"
    )
    assert run_trial(assertions_only) is False
    with pytest.raises(TrialError):
        run_trial(mixed)
