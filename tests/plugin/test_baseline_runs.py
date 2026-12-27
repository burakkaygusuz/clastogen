from __future__ import annotations

import json

import pytest
from pytest_check import check

from tests.plugin.helpers import AGENT


def test_baseline_performs_ten_runs_and_reports_laplace_p0(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_laplace="""
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=1)
def test_counted():
    assert len(agent.PROMPT) > 0
""",
    )
    json_out = pytester.path / "out.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}", "-v")
    assert result.ret == pytest.ExitCode.OK, result.stdout.str()

    data = json.loads(json_out.read_text(encoding="utf-8"))
    (baseline,) = data["baselines"]
    check.equal(baseline["runs"], 10)
    check.equal(baseline["successes"], 10)
    check.almost_equal(baseline["p0"], 11 / 12)
    check.equal(baseline["stable"], True)
    check.is_in("p0=0.917", result.stdout.str())


_BREAKS_ON_RERUN = """
import pytest, {agent_mod} as agent

calls = {{"n": 0}}

@pytest.mark.clastogen(target="{agent_mod}:PROMPT", max_mutants=1)
def test_breaks():
    calls["n"] += 1
    if calls["n"] > 1:
        {action}
"""


def test_broken_and_flaky_baselines_are_rejected_with_reason(pytester: pytest.Pytester) -> None:
    cases = (
        (
            "err",
            'raise RuntimeError("boom")',
            "unexpected execution error: RuntimeError",
            "ERROR",
            "baseline: unexpected execution error: RuntimeError",
            pytest.ExitCode.TESTS_FAILED,
            False,
        ),
        (
            "skip",
            'pytest.skip("flaky dependency")',
            "test skipped during baseline",
            "SKIPPED",
            "test skipped during baseline",
            pytest.ExitCode.OK,
            False,
        ),
        (
            "flaky",
            "assert False",
            None,
            "SKIPPED",
            "baseline: unstable",
            pytest.ExitCode.OK,
            True,
        ),
    )
    for name, action, error, status, mutant_error, exit_code, expect_flaky in cases:
        agent_mod = f"agent_{name}"
        test_mod = f"test_breaks_{name}"
        pytester.makepyfile(
            **{
                agent_mod: AGENT,
                test_mod: _BREAKS_ON_RERUN.format(agent_mod=agent_mod, action=action),
            }
        )
        json_out = pytester.path / f"out_{name}.json"
        result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}", f"{test_mod}.py")

        result.assert_outcomes(passed=1)
        assert result.ret == exit_code, f"{name}: {result.stdout.str()}"
        data = json.loads(json_out.read_text(encoding="utf-8"))
        (baseline,) = data["baselines"]
        assert (baseline["stable"], baseline["error"]) == (False, error), name
        (mutant,) = data["results"]
        assert (mutant["status"], mutant["error"]) == (status, mutant_error), name
        assert ("Flaky tests" in result.stdout.str()) is expect_flaky, name
        if not expect_flaky:
            assert mutant_error in result.stdout.str(), name


def test_baseline_error_outcome_does_not_depend_on_test_order(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_a="""
import pytest, agent
ORIGINAL = agent.PROMPT

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=1)
def test_kills():
    assert agent.PROMPT == ORIGINAL
""",
        test_b=_BREAKS_ON_RERUN.format(agent_mod="agent", action='raise RuntimeError("boom")'),
    )
    for files in (("test_a.py", "test_b.py"), ("test_b.py", "test_a.py")):
        result = pytester.runpytest("--clastogen", *files)
        assert result.ret == pytest.ExitCode.OK, f"{files}: {result.stdout.str()}"
        result.stdout.fnmatch_lines(["*Mutation Score: 100.0% (1 of 1 killed)*"])


def test_pytest_exit_during_baseline_stops_the_session(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_breaks=_BREAKS_ON_RERUN.format(agent_mod="agent", action='pytest.exit("abort requested")'),
    )
    result = pytester.runpytest("--clastogen")

    assert result.ret == pytest.ExitCode.INTERRUPTED, result.stdout.str()
    assert "abort requested" in result.stdout.str()


def test_no_baseline_when_every_mutant_is_already_killed(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_order="""
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_strong():
    assert "never approve refunds over $50." in agent.PROMPT
    assert "must always verify identity" in agent.PROMPT

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_counted():
    with open("counted_calls.txt", "a") as fh:
        fh.write("x")
""",
    )
    json_out = pytester.path / "out.json"
    pytester.runpytest("--clastogen", f"--clastogen-json={json_out}").assert_outcomes(passed=2)

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert [b["test_id"].split("::")[-1] for b in data["baselines"]] == ["test_strong"]
    assert (pytester.path / "counted_calls.txt").read_text(encoding="utf-8") == "x"


def test_noisy_baseline_is_flagged_below_ninety_percent(pytester: pytest.Pytester) -> None:
    for idx, (failing_calls, warned) in enumerate((((2, 3), True), ((2,), False))):
        app_mod = f"app_{idx}"
        test_mod = f"test_noisy_{idx}"
        pytester.makepyfile(
            **{
                app_mod: 'SYSTEM_PROMPT = "You are an assistant. You must never leak secrets."',
                test_mod: f"""
import pytest

call_count = 0

@pytest.mark.clastogen(target="{app_mod}:SYSTEM_PROMPT", max_mutants=1)
def test_noisy():
    global call_count
    call_count += 1
    assert call_count not in {failing_calls}
""",
            }
        )
        json_out, md_out = pytester.path / f"out_{idx}.json", pytester.path / f"out_{idx}.md"
        stdout = pytester.runpytest(
            "--clastogen", f"--clastogen-json={json_out}", f"--clastogen-md={md_out}", f"{test_mod}.py"
        ).stdout.str()
        assert (
            f"Noisy baselines (pass rate < 90%): false KILLs can exceed alpha for {test_mod}.py::test_noisy" in stdout
        ) is warned, f"failing_calls={failing_calls}"
        assert [b["noisy"] for b in json.loads(json_out.read_text(encoding="utf-8"))["baselines"]] == [warned]
        assert (
            "Noisy baselines (false KILLs can exceed alpha): ` test_noisy `" in md_out.read_text(encoding="utf-8")
        ) is warned
