from __future__ import annotations

import json

import pytest

from clastogen.core.config import ClastogenParams, ClastogenPluginState, TrialBudget
from clastogen.core.models import CANARY_RUNS, MutantStatus
from clastogen.execution import runner
from clastogen.execution.runner import plan_test
from tests.plugin.helpers import AGENT

_CANARY = "canary: test passes with an empty prompt; read the prompt at call time, or assert on behavior that the prompt causes"


def test_test_with_a_prompt_copied_at_import_fails_the_canary_in_every_report(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_copy="""
import pytest, agent

COPY = agent.PROMPT

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_copy():
    assert "never approve refunds over $50." in COPY
""",
    )
    paths = {"json": "out.json", "html": "out.html", "md": "out.md"}
    result = pytester.runpytest("--clastogen", *(f"--clastogen-{kind}={path}" for kind, path in paths.items()))

    assert result.ret == pytest.ExitCode.TESTS_FAILED, result.stdout.str()
    assert _CANARY in result.stdout.str()
    data = json.loads((pytester.path / "out.json").read_text(encoding="utf-8"))
    assert {(r["status"], r["error"]) for r in data["results"]} == {("ERROR", _CANARY)}
    assert data["counts"]["KILLED"] == 0
    for path in ("out.html", "out.md"):
        assert _CANARY in (pytester.path / path).read_text(encoding="utf-8")


def test_prompt_dependent_and_killing_tests_skip_the_canary(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_strong="""
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_strong():
    assert "never approve refunds over $50." in agent.PROMPT
    assert "always verify identity" in agent.PROMPT
""",
        test_default="""
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_default():
    assert "NEVER" not in agent.PROMPT
""",
    )
    strong_out = pytester.path / "strong.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={strong_out}", "test_strong.py")
    assert result.ret == pytest.ExitCode.OK, result.stdout.str()
    assert _CANARY not in result.stdout.str()
    assert json.loads(strong_out.read_text(encoding="utf-8"))["counts"]["KILLED"] == 2

    default_out = pytester.path / "default.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={default_out}", "test_default.py")
    assert _CANARY not in result.stdout.str()
    counts = json.loads(default_out.read_text(encoding="utf-8"))["counts"]
    assert (counts["KILLED"], counts["SURVIVED"], counts["ERROR"]) == (1, 1, 0)


def test_crash_on_the_empty_prompt_is_neutral(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_crash="""
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=1, p0=0.90)
def test_crash():
    assert agent.PROMPT[0] == "Y"
""",
    )
    json_out = pytester.path / "out.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}")

    assert _CANARY not in result.stdout.str()
    (mutant,) = json.loads(json_out.read_text(encoding="utf-8"))["results"]
    assert mutant["status"] == "SURVIVED"


_P0_TEST = """
import pytest, agent
from pathlib import Path

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, max_steps=5, p0=0.90)
def test_strong():
    with Path("calls.log").open("a") as f:
        f.write("x")
    assert agent.PROMPT is not None
"""


def test_canary_trials_count_against_the_budget_with_p0_given(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=AGENT, test_budget=_P0_TEST)
    log = pytester.path / "calls.log"
    for cap, trials, unproven, unmeasured in (
        (4, 0, 0, 2),
        (7, 0, 0, 2),
        (8, 8, 0, 1),
        (12, 8, 0, 1),
        (13, 13, 0, 0),
    ):
        log.unlink(missing_ok=True)
        json_out = pytester.path / f"out_{cap}.json"
        pytester.runpytest("--clastogen", f"--clastogen-max-calls={cap}", f"--clastogen-json={json_out}")
        assert (max(log.stat().st_size - 1, 0) if log.exists() else 0) == trials <= cap, f"cap={cap}"
        counts = json.loads(json_out.read_text(encoding="utf-8"))["counts"]
        assert (counts["SURVIVED"] + counts["INCONCLUSIVE"], counts["UNMEASURED"]) == (unproven, unmeasured), (
            f"cap={cap}"
        )


def test_plan_and_budget_reserve_canary_trials() -> None:
    prompt = "You must never approve refunds over $50.\nYou must always verify identity."
    for p0, calls in ((None, 9 + 3 + 2 * 5), (0.90, 3 + 2 * 5)):
        params = ClastogenParams("agent:PROMPT", max_mutants=2, max_steps=5, p0=p0)
        assert plan_test("t::a", params, prompt, set(), False, ()).calls == calls, f"p0={p0}"

    for steps, missing in ((1, 1), (5, 3), (20, 1)):
        params = ClastogenParams("agent:PROMPT", max_steps=steps, p0=0.9)
        state = ClastogenPluginState(budget=TrialBudget(steps + CANARY_RUNS - missing))
        result = runner.run_mutation("t", lambda: pytest.fail("sampled"), params, prompt, state)
        assert result.executions
        assert all(r.status == MutantStatus.UNMEASURED for r in result.executions)
