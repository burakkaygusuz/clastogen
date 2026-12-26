from __future__ import annotations

import pytest

from tests.plugin.helpers import AGENT

_TESTS = """
import pytest
from pathlib import Path
import agent

def _log():
    with Path("calls.log").open("a") as f:
        f.write("x")

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_strong():
    _log()
    assert "never approve refunds over $50." in agent.PROMPT
    assert "always verify identity" in agent.PROMPT

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, oracle_samples=5)
def test_probe():
    _log()
    assert agent.PROMPT
"""


def test_collect_only_previews_worst_case_calls_without_running_anything(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=AGENT, test_preview=_TESTS)
    for oracle, mutant_runs, calls in ((False, 2, 52), (True, 4, 67)):
        json_out = pytester.path / f"out_{oracle}.json"
        args = ["--clastogen", "--collect-only", f"--clastogen-json={json_out}", "--clastogen-fail-under=80"]
        if oracle:
            args.append("--clastogen-oracle")
        result = pytester.runpytest(*args)
        stdout = result.stdout.str()
        assert result.ret == 0, f"oracle={oracle}: {stdout}"
        assert not (pytester.path / "calls.log").exists()
        assert not json_out.exists()
        assert f"2 marked tests, 2 rules, {mutant_runs} mutant runs (0 suppressed)" in stdout
        assert f"At most {calls} test calls" in stdout


def test_collect_only_probe_alone_and_without_marked_tests(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_probe="""
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", oracle_samples=5)
def test_probe():
    assert agent.PROMPT
""",
    )
    result = pytester.runpytest("--clastogen", "--collect-only", "test_probe.py")
    stdout = result.stdout.str()
    assert result.ret == 0
    assert "1 marked tests, 0 rules, 0 mutant runs (0 suppressed)" in stdout
    assert "At most 0 test calls" in stdout

    pytester.makepyfile(test_plain="def test_plain():\n    assert True\n")
    result = pytester.runpytest("--clastogen", "--collect-only", "test_plain.py")
    assert result.ret == 0
    assert "Clastogen: No @pytest.mark.clastogen tests collected." in result.stdout.str()


def test_collect_only_reports_a_mutant_id_collision_as_a_usage_error(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    from clastogen.core.models import Mutant
    from clastogen.mutation.mutator import PromptMutator

    a = Mutant.create("agent:PROMPT", "op_a", "x", "y", "prompt one", "d")
    b = Mutant.create("agent:PROMPT", "op_a", "x", "y", "prompt two", "d")
    monkeypatch.setattr(PromptMutator, "_builtin_mutants", lambda self, prompt, max_mutants: [a, b])
    pytester.makepyfile(agent=AGENT, test_preview=_TESTS)
    result = pytester.runpytest_inprocess("--clastogen", "--collect-only")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*share mutant ID ????????????: 'op_a' and 'op_a'*"])
    assert "INTERNALERROR" not in result.stdout.str() + result.stderr.str()


def test_preview_resolves_each_selected_marker_once(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from clastogen.pytest_plugin import validation

    pytester.makepyfile(agent=AGENT, test_preview=_TESTS)
    resolve = Mock(wraps=validation.resolve_target)
    monkeypatch.setattr(validation, "resolve_target", resolve)
    result = pytester.runpytest_inprocess("--clastogen", "--collect-only", "-k", "strong")
    assert result.ret == 0
    resolve.assert_called_once_with("agent:PROMPT")
    assert "in addition to the original tests" in result.stdout.str()
