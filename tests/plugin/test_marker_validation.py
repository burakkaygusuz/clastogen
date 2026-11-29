from __future__ import annotations

import json
from dataclasses import replace

import pytest

from clastogen.models import ClastogenParams
from clastogen.runner import kill_possible


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ('max_mutants="3"', "max_mutants must be an integer >= 1, got '3'"),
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
    ],
)
def test_invalid_marker_values_raise_usage_error(pytester: pytest.Pytester, args: str, message: str) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."',
        test_audit=f"""
import pytest

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT", {args})
def test_bad():
    assert True
""",
    )
    result = pytester.runpytest("--clastogen")
    stderr = result.stderr.str()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "Invalid @pytest.mark.clastogen arguments on 'test_audit.py::test_bad'" in stderr
    assert message in stderr


@pytest.mark.parametrize(
    ("decorators", "message"),
    [
        (
            '@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")\n@pytest.mark.clastogen(target="app:OTHER")',
            "has more than one @pytest.mark.clastogen",
        ),
        ('@pytest.mark.xfail(strict=True)\n@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")', "is marked xfail"),
        ('@pytest.mark.clastogen(target="app:SYSTEM_PROMPT", max_steps=1)', "can never kill a mutant"),
    ],
)
def test_a_marker_clastogen_would_misread_fails_before_any_trial(
    pytester: pytest.Pytester, decorators: str, message: str
) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."\nOTHER = "Always greet the user first."',
        test_audit=f"""
import pytest

{decorators}
def test_misread():
    assert True
""",
    )
    result = pytester.runpytest("--clastogen")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert f"Test 'test_audit.py::test_misread' {message}" in result.stderr.str()
    assert "passed" not in result.stdout.str()


def test_a_conditional_xfail_with_a_false_condition_is_not_marked_xfail(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."',
        test_audit="""
import pytest

@pytest.mark.xfail(False, reason="x")
@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")
def test_misread():
    assert True
""",
    )
    result = pytester.runpytest("--clastogen", "--collect-only")
    assert "is marked xfail" not in result.stderr.str()


def test_kill_possible_needs_enough_fails_for_the_alpha_split_over_the_tests() -> None:
    params = ClastogenParams(target="app:SYSTEM_PROMPT", max_steps=3)
    assert not kill_possible(params, tests=1)
    assert kill_possible(replace(params, max_steps=4), tests=1)
    assert not kill_possible(replace(params, max_steps=4), tests=2)
    assert kill_possible(replace(params, max_steps=5), tests=2)
    assert not kill_possible(
        ClastogenParams(target="m:P", p0=0.95, delta=0.1, alpha=0.1, beta=0.1, max_steps=2), tests=1
    )


def test_an_xfail_condition_that_cannot_be_evaluated_is_left_to_pytest(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."',
        test_audit="""
import pytest

@pytest.mark.xfail("undefined_name")
@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")
def test_broken_condition():
    assert True

def test_other():
    assert True
""",
    )
    result = pytester.runpytest("--clastogen")
    assert "INTERNALERROR" not in result.stdout.str() + result.stderr.str()
    result.assert_outcomes(passed=1, errors=1)


@pytest.mark.parametrize(("strict", "outcome"), [(False, {"xpassed": 1}), (True, {"failed": 1})])
def test_an_xfail_applied_at_run_time_stops_the_mutation(
    pytester: pytest.Pytester, strict: bool, outcome: dict[str, int]
) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."',
        test_audit=f"""
import pytest

@pytest.fixture
def late_xfail(request):
    request.applymarker(pytest.mark.xfail(reason="x", strict={strict}))

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")
def test_late(late_xfail):
    assert True
""",
    )
    result = pytester.runpytest("--clastogen", "--clastogen-json=r.json")
    result.assert_outcomes(**outcome)
    assert json.loads((pytester.path / "r.json").read_text(encoding="utf-8"))["results"] == []


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ('"app:MISSING"', "Failed to resolve target 'app:MISSING' for test 'test_audit.py::test_bad'"),
        ('"nomodule:PROMPT"', "Failed to resolve target 'nomodule:PROMPT'"),
        ('"app:NUMBER"', "Target 'app:NUMBER' in test 'test_audit.py::test_bad' must be a string, got int"),
    ],
)
def test_bad_target_aborts_before_any_test_body_runs(pytester: pytest.Pytester, target: str, message: str) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."\nNUMBER = 3\n',
        test_audit=f"""
import pytest

def test_first():
    open("ran", "w").close()

@pytest.mark.clastogen(target={target}, p0=0.9)
def test_bad():
    pass
""",
    )
    result = pytester.runpytest("--clastogen")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert message in result.stderr.str()
    assert not (pytester.path / "ran").exists()


def test_a_deselected_bad_marker_is_not_validated(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_audit="""
import pytest

def test_good():
    pass

@pytest.mark.clastogen(target="app:MISSING")
def test_bad():
    pass
"""
    )
    pytester.runpytest("--clastogen", "-k", "good").assert_outcomes(passed=1)
    pytester.runpytest().assert_outcomes(passed=2)


def test_a_bad_target_is_reported_before_a_weak_marker(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."',
        test_audit="""
import pytest

@pytest.mark.clastogen(target="app:MISSING", p0=0.9)
def test_bad():
    pass

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT", max_steps=1)
def test_weak():
    pass
""",
    )
    result = pytester.runpytest("--clastogen")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "Failed to resolve target 'app:MISSING'" in result.stderr.str()


def test_bad_marker_errors_the_marked_tests_on_xdist_workers(pytester: pytest.Pytester, subprocess_env: None) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."',
        test_audit="""
import pytest

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT", maxmutants=5)
def test_bad():
    pass
""",
    )
    result = pytester.runpytest_subprocess("--clastogen", "-n", "2")
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.assert_outcomes(errors=1)
    assert "INTERNALERROR" not in result.stdout.str()
    assert "unexpected keyword argument 'maxmutants'" in result.stdout.str()


def _probe_pair(pytester: pytest.Pytester, probe_args: str, test_args: str, probe_target: str = "app:A") -> None:
    pytester.makepyfile(
        app='A = "You must never leak secrets."\nB = "You must always verify identity."\n',
        test_audit=f"""
import pytest

@pytest.mark.clastogen(target="app:A", p0=0.9, {test_args})
def test_suite():
    pass

@pytest.mark.clastogen(target="{probe_target}", oracle_samples=5, {probe_args})
def test_probe():
    pass
""",
    )


def test_probe_with_a_different_max_mutants_is_rejected(pytester: pytest.Pytester) -> None:
    _probe_pair(pytester, "max_mutants=3", "max_mutants=5")
    result = pytester.runpytest("--clastogen")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    stderr = result.stderr.str()
    assert "Probe 'test_audit.py::test_probe' has max_mutants=3" in stderr
    assert "test 'test_audit.py::test_suite' has max_mutants=5" in stderr


def test_probe_max_mutants_mismatch_errors_the_marked_tests_on_xdist_workers(
    pytester: pytest.Pytester, subprocess_env: None
) -> None:
    _probe_pair(pytester, "max_mutants=3", "max_mutants=5")
    result = pytester.runpytest_subprocess("--clastogen", "-n", "2")
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert "INTERNALERROR" not in result.stdout.str()
    assert "Probe 'test_audit.py::test_probe' has max_mutants=3" in result.stdout.str()


def test_probe_with_the_same_max_mutants_passes(pytester: pytest.Pytester) -> None:
    _probe_pair(pytester, "max_mutants=3", "max_mutants=3")
    pytester.runpytest("--clastogen").assert_outcomes(passed=2)


def test_probe_alone_passes(pytester: pytest.Pytester) -> None:
    _probe_pair(pytester, "max_mutants=3", "max_mutants=3")
    pytester.runpytest("--clastogen", "-k", "probe").assert_outcomes(passed=1, deselected=1)


def test_max_mutants_are_compared_per_target(pytester: pytest.Pytester) -> None:
    _probe_pair(pytester, "max_mutants=3", "max_mutants=5", probe_target="app:B")
    pytester.runpytest("--clastogen").assert_outcomes(passed=2)
