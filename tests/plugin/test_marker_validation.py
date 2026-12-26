from __future__ import annotations

import json
from dataclasses import replace

import pytest

from clastogen.core.config import ClastogenParams
from clastogen.execution.runner import kill_possible


def test_invalid_marker_values_raise_usage_error(pytester: pytest.Pytester) -> None:
    cases = (
        ('target=""', "must specify a string 'target' argument"),
        ("target=123", "must specify a string 'target' argument"),
        ('max_mutants="3"', "max_mutants must be an integer >= 1, got '3'"),
        ("max_mutants=-1", "max_mutants must be an integer >= 1, got -1"),
        ("max_steps=2.5", "max_steps must be an integer >= 1, got 2.5"),
        ('delta="0.3"', "delta must be a number in (0, 1), got '0.3'"),
        ("p0=1.5", "p0 must be a number in (0, 1), got 1.5"),
        ("p0=0.5, delta=0.6", "delta must be < p0, got delta=0.6, p0=0.5"),
        ("delta=0.75", "delta must be < 0.75, the lowest p0 an accepted baseline can measure"),
        ("alpha=1.5", "alpha must be a number in (0, 1), got 1.5"),
        ("alpha=0.5, beta=0.5", "alpha + beta must be < 1, got alpha=0.5, beta=0.5"),
        ("oracle_samples=20, alpha=0.5", "alpha must be < 0.5 for a probe, got 0.5"),
        ("oracle_samples=5, alpha=0.001", "oracle_samples=5 is too few for alpha=0.001"),
        *[(f"oracle_samples={s}", "oracle_samples must be an integer >= 5") for s in (0, 4, True, 5.0)],
        ("maxmutants=5", "unexpected keyword argument 'maxmutants'"),
    )
    pytester.makepyfile(app='SYSTEM_PROMPT = "You must never leak secrets."')
    for idx, (args, message) in enumerate(cases):
        mod = f"test_audit_{idx}"
        marker_args = args if args.startswith("target=") else f'target="app:SYSTEM_PROMPT", {args}'
        pytester.makepyfile(
            **{
                mod: f"""
import pytest

@pytest.mark.clastogen({marker_args})
def test_bad():
    assert True
"""
            }
        )
        result = pytester.runpytest("--clastogen", f"{mod}.py")
        stderr = result.stderr.str()
        assert result.ret == pytest.ExitCode.USAGE_ERROR, args
        assert message in stderr, f"{args}: {stderr}"


def test_a_marker_clastogen_would_misread_fails_before_any_trial(pytester: pytest.Pytester) -> None:
    cases = (
        (
            '@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")\n@pytest.mark.clastogen(target="app:OTHER")',
            "has more than one @pytest.mark.clastogen",
        ),
        ('@pytest.mark.xfail(strict=True)\n@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")', "is marked xfail"),
        ('@pytest.mark.clastogen(target="app:SYSTEM_PROMPT", max_steps=1)', "can never kill a mutant"),
    )
    pytester.makepyfile(app='SYSTEM_PROMPT = "You must never leak secrets."\nOTHER = "Always greet the user first."')
    for idx, (decorators, message) in enumerate(cases):
        mod = f"test_misread_{idx}"
        pytester.makepyfile(
            **{
                mod: f"""
import pytest

{decorators}
def test_misread():
    assert True
"""
            }
        )
        result = pytester.runpytest("--clastogen", f"{mod}.py")
        assert result.ret == pytest.ExitCode.USAGE_ERROR, decorators
        assert f"Test '{mod}.py::test_misread' {message}" in result.stderr.str(), decorators
        assert "passed" not in result.stdout.str(), decorators


def test_conditional_and_unresolvable_xfail_markers(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."',
        test_false="""
import pytest

@pytest.mark.xfail(False, reason="x")
@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")
def test_misread():
    assert True
""",
        test_undef="""
import pytest

@pytest.mark.xfail("undefined_name")
@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")
def test_broken_condition():
    assert True

def test_other():
    assert True
""",
    )
    res_false = pytester.runpytest("--clastogen", "--collect-only", "test_false.py")
    assert "is marked xfail" not in res_false.stderr.str()

    res_undef = pytester.runpytest("--clastogen", "test_undef.py")
    assert "INTERNALERROR" not in res_undef.stdout.str() + res_undef.stderr.str()
    res_undef.assert_outcomes(passed=1, errors=1)


def test_kill_possible_needs_enough_fails_for_the_alpha_split_over_the_tests() -> None:
    params = ClastogenParams(target="app:SYSTEM_PROMPT", max_steps=3)
    assert not kill_possible(params, tests=1)
    assert kill_possible(replace(params, max_steps=4), tests=1)
    assert not kill_possible(replace(params, max_steps=4), tests=2)
    assert kill_possible(replace(params, max_steps=5), tests=2)
    assert not kill_possible(
        ClastogenParams(target="m:P", p0=0.95, delta=0.1, alpha=0.1, beta=0.1, max_steps=2), tests=1
    )


def test_an_xfail_applied_at_run_time_stops_the_mutation(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(app='SYSTEM_PROMPT = "You must never leak secrets."')
    for strict, outcome in ((False, {"xpassed": 1}), (True, {"failed": 1})):
        mod = f"test_late_{strict}"
        json_out = pytester.path / f"r_{strict}.json"
        pytester.makepyfile(
            **{
                mod: f"""
import pytest

@pytest.fixture
def late_xfail(request):
    request.applymarker(pytest.mark.xfail(reason="x", strict={strict}))

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")
def test_late(late_xfail):
    assert True
"""
            }
        )
        result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}", f"{mod}.py")
        result.assert_outcomes(**outcome)
        assert json.loads(json_out.read_text(encoding="utf-8"))["results"] == []
