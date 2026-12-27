from __future__ import annotations

import json
from types import ModuleType
from unittest.mock import patch

import pytest


def test_injection_failure_is_a_per_mutant_error_and_the_test_still_passes(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent="""
from dataclasses import dataclass

@dataclass(frozen=True)
class Cfg:
    system: str = "You must never approve refunds over $50. You must always verify identity."

CFG = Cfg()
""",
        test_frozen="""
import pytest, agent

@pytest.mark.clastogen(target="agent:CFG.system", max_mutants=2, p0=0.90)
def test_frozen():
    assert "never approve" in agent.CFG.system
""",
    )
    json_out = pytester.path / "out.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}")

    result.assert_outcomes(passed=1)
    results = json.loads(json_out.read_text(encoding="utf-8"))["results"]
    assert [r["status"] for r in results] == ["ERROR", "ERROR"]
    assert all("prompt injection failed: FrozenInstanceError" in r["error"] for r in results), results


def test_prompt_injection_scans_modules_once_per_mutant(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    from clastogen.core.models import Mutant
    from clastogen.execution import runner
    from clastogen.mutation import injection
    from clastogen.stats.sprt import SPRT, SPRTConfig

    scans: list[str] = []
    real_scan = injection._aliasing_modules

    def counting_scan(owner: object, attr: str, original: object) -> list[ModuleType]:
        scans.append("scan")
        return real_scan(owner, attr, original)

    monkeypatch.setattr(injection, "_aliasing_modules", counting_scan)
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You are an assistant. You must never leak secrets."\n',
        test_scan="""
import pytest
from app import SYSTEM_PROMPT

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT", max_mutants=2, p0=0.90)
def test_runs_many_trials():
    pass
""",
    )
    result = pytester.runpytest_inprocess("--clastogen")
    result.assert_outcomes(passed=1)
    assert len(scans) == 3

    mutant = Mutant.create("app:SYSTEM_PROMPT", "delete_constraint", "a", "", "", "delete")
    with patch.object(runner, "inject_prompt") as inject:
        record = runner._evaluate_mutant("t", lambda: True, mutant, SPRT(SPRTConfig(max_steps=5)))
        inject.assert_called_once()
        assert record.sample_count is not None
        assert 1 <= record.sample_count <= 5
