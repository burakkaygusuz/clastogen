from __future__ import annotations

import pytest


def test_bad_target_aborts_before_any_test_body_runs(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(app='SYSTEM_PROMPT = "You must never leak secrets."\nNUMBER = 3\n')
    cases = (
        ('"app:MISSING"', "Failed to resolve target 'app:MISSING'"),
        ('"nomodule:PROMPT"', "Failed to resolve target 'nomodule:PROMPT'"),
        ('"app:NUMBER"', "must be a string, got int"),
    )
    for idx, (target, message) in enumerate(cases):
        mod = f"test_bad_target_{idx}"
        marker_file = pytester.path / f"ran_{idx}"
        pytester.makepyfile(
            **{
                mod: f"""
import pytest

def test_first():
    open({str(marker_file)!r}, "w").close()

@pytest.mark.clastogen(target={target}, p0=0.9)
def test_bad():
    pass
"""
            }
        )
        result = pytester.runpytest("--clastogen", f"{mod}.py")
        assert result.ret == pytest.ExitCode.USAGE_ERROR, target
        assert message in result.stderr.str(), f"{target}: {result.stderr.str()}"
        assert not marker_file.exists(), target


def test_deselected_bad_marker_and_error_precedence(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        app='SYSTEM_PROMPT = "You must never leak secrets."',
        test_deselect="""
import pytest

def test_good():
    pass

@pytest.mark.clastogen(target="app:MISSING")
def test_bad():
    pass
""",
        test_precedence="""
import pytest

@pytest.mark.clastogen(target="app:MISSING", p0=0.9)
def test_bad():
    pass

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT", max_steps=1)
def test_weak():
    pass
""",
    )
    pytester.runpytest("--clastogen", "-k", "good", "test_deselect.py").assert_outcomes(passed=1)
    pytester.runpytest("test_deselect.py").assert_outcomes(passed=2)
    result = pytester.runpytest("--clastogen", "test_precedence.py")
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


def _probe_pair(
    pytester: pytest.Pytester, mod: str, probe_args: str, test_args: str, probe_target: str = "app:A"
) -> None:
    pytester.makepyfile(
        app='A = "You must never leak secrets."\nB = "You must always verify identity."\n',
        **{
            mod: f"""
import pytest

@pytest.mark.clastogen(target="app:A", p0=0.9, {test_args})
def test_suite():
    pass

@pytest.mark.clastogen(target="{probe_target}", oracle_samples=5, {probe_args})
def test_probe():
    pass
"""
        },
    )


def test_probe_max_mutants_validation(pytester: pytest.Pytester) -> None:
    _probe_pair(pytester, "test_mismatch", "max_mutants=3", "max_mutants=5")
    res = pytester.runpytest("--clastogen", "test_mismatch.py")
    assert res.ret == pytest.ExitCode.USAGE_ERROR
    assert "Probe 'test_mismatch.py::test_probe' has max_mutants=3" in res.stderr.str()
    assert "test 'test_mismatch.py::test_suite' has max_mutants=5" in res.stderr.str()

    _probe_pair(pytester, "test_match", "max_mutants=3", "max_mutants=3")
    pytester.runpytest("--clastogen", "test_match.py").assert_outcomes(passed=2)
    pytester.runpytest("--clastogen", "-k", "probe", "test_match.py").assert_outcomes(passed=1, deselected=1)

    _probe_pair(pytester, "test_per_target", "max_mutants=3", "max_mutants=5", probe_target="app:B")
    pytester.runpytest("--clastogen", "test_per_target.py").assert_outcomes(passed=2)


def test_probe_max_mutants_mismatch_errors_the_marked_tests_on_xdist_workers(
    pytester: pytest.Pytester, subprocess_env: None
) -> None:
    _probe_pair(pytester, "test_audit", "max_mutants=3", "max_mutants=5")
    result = pytester.runpytest_subprocess("--clastogen", "-n", "2")
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert "INTERNALERROR" not in result.stdout.str()
    assert "Probe 'test_audit.py::test_probe' has max_mutants=3" in result.stdout.str()
