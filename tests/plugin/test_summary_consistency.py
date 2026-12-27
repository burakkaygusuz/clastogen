from __future__ import annotations

import json

import pytest
from pytest_check import check

from tests.plugin.helpers import AGENT, WEAK

_UNRELATED = """
@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_unrelated():
    assert True
"""

_STRONG = """
@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_strong():
    assert "never approve refunds over $50." in agent.ask()
    assert "must always verify identity" in agent.ask()
"""


def test_survived_does_not_mask_killed_regardless_of_order(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=AGENT)
    for unrelated_first in (True, False):
        mod = f"test_order_{unrelated_first}"
        body = _UNRELATED + _STRONG if unrelated_first else _STRONG + _UNRELATED
        pytester.makepyfile(**{mod: "import pytest, agent\n" + body})
        json_out = pytester.path / f"out_{unrelated_first}.json"
        result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}", f"{mod}.py")
        stdout = result.stdout.str()
        data = json.loads(json_out.read_text(encoding="utf-8"))
        check.is_in("Mutation Score: 100.0% (2 of 2 killed)", stdout)
        check.equal(data["counts"]["KILLED"], 2)
        check.equal(data["counts"]["SURVIVED"], 0)
        check.equal(data["mutation_score"], 100.0)
        check.equal(data["counts"]["ERROR"], 0)
        check.equal(result.ret, pytest.ExitCode.OK)


def test_test_never_touching_prompt_fails_canary_without_body_hint(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=AGENT, test_k2="import pytest, agent\n" + _UNRELATED)
    json_out = pytester.path / "out.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}")
    stdout = result.stdout.str()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    check.is_in("canary: test passes with an empty prompt", stdout)
    check.is_not_in("exception in the test body", stdout)
    check.is_in("Mutation Score: N/A (0 of 0 killed; not scored: 2 error)", stdout)
    check.equal(data["counts"]["ERROR"], 2)
    check.equal(data["counts"]["SURVIVED"], 0)
    check.equal(result.ret, pytest.ExitCode.TESTS_FAILED)


def test_terminal_json_and_fail_under_agree_with_flaky_baseline(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_k3="""
import pytest, agent

calls = {"n": 0}

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_flaky():
    calls["n"] += 1
    agent.ask()
    assert calls["n"] == 1

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_weak():
    assert len(agent.ask()) > 0

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_strong():
    assert "never approve refunds over $50." in agent.ask()
""",
    )
    json_out = pytester.path / "out.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}", "--clastogen-fail-under=100")
    stdout = result.stdout.str()
    data = json.loads(json_out.read_text(encoding="utf-8"))

    score = data["mutation_score"]
    assert score is not None
    assert f"Mutation Score: {score:.1f}% (" in stdout
    assert f"Clastogen fail-under 100.0%: FAILED (score {score:.1f}%)" in stdout
    assert result.ret == pytest.ExitCode.TESTS_FAILED, result.stdout.str()

    assert sorted(b["stable"] for b in data["baselines"]) == [False, True, True]
    flaky = [b for b in data["baselines"] if not b["stable"]]
    assert [b["test_id"].split("::")[-1] for b in flaky] == ["test_flaky"]
    assert "Flaky tests (not mutated: baseline pass rate < 80%)" in stdout
    assert "::test_flaky: 1/10 baseline runs passed" in stdout


def test_fail_under_edge_cases(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_none="""
import pytest

calls = {"n": 0}

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=1, p0=0.90)
def test_skips_under_mutation():
    calls["n"] += 1
    if calls["n"] > 1:
        pytest.skip("skipped during mutation")
""",
        test_ok="import pytest, agent\n" + _STRONG,
        test_weak=WEAK,
    )
    res_none = pytester.runpytest("--clastogen", "--clastogen-fail-under=80", "test_none.py")
    assert "Clastogen fail-under 80.0%: FAILED (no measurable mutants)" in res_none.stdout.str()
    assert res_none.ret == pytest.ExitCode.TESTS_FAILED

    res_ok = pytester.runpytest("--clastogen", "--clastogen-fail-under=50", "test_ok.py")
    assert "FAILED" not in res_ok.stdout.str().split("Mutation Testing Summary", 1)[1]
    assert res_ok.ret == pytest.ExitCode.OK

    res_empty = pytester.runpytest("--clastogen", "--clastogen-fail-under=50", "-k", "nothing_matches", "test_weak.py")
    assert res_empty.ret == pytest.ExitCode.NO_TESTS_COLLECTED
    assert "fail-under 50.0%: FAILED" not in res_empty.stdout.str()


def test_any_mutant_error_fails_session_with_reason(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_err="""
import pytest, agent

ORIGINAL = agent.PROMPT

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_errors_under_mutation():
    if agent.PROMPT != ORIGINAL:
        if "must always" not in agent.PROMPT:
            raise KeyError("boom")
        assert False
""",
    )
    result = pytester.runpytest("--clastogen", "--clastogen-fail-under=50")
    assert result.ret == pytest.ExitCode.TESTS_FAILED, result.stdout.str()
    result.stdout.fnmatch_lines(["*Mutation Score: 100.0%*", "*Clastogen: 1 mutant error(s)*"])


def test_pytest_fail_kills_mutant(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You are an assistant. You must never leak secrets."',
        test_audit="""
import pytest
from app import SYSTEM_PROMPT

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT", max_mutants=1)
def test_secrets():
    if "never" not in SYSTEM_PROMPT:
        pytest.fail("Security rule violated!")
""",
    )
    result = pytester.runpytest("--clastogen")
    result.assert_outcomes(passed=1)
    assert "Mutation Score: 100.0% (1 of 1 killed)" in result.stdout.str()
