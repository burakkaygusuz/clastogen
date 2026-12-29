from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from clastogen.pytest_plugin import plugin, validation
from tests.plugin.helpers import AGENT

_TEST = """
import pytest, agent
from pathlib import Path

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, max_steps=5)
def test_strong():
    with Path("calls.log").open("a") as f:
        f.write("x")
    assert "never approve refunds over $50." in agent.PROMPT
    assert "always verify identity" in agent.PROMPT
"""

_PROBE = """
import pytest, agent
from pathlib import Path

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, oracle_samples=5)
def test_probe():
    with Path("calls.log").open("a") as f:
        f.write("x")
    assert "never approve refunds over $50." in agent.PROMPT
    assert "always verify identity" in agent.PROMPT
"""


def _trials(pytester: pytest.Pytester) -> int:
    log = pytester.path / "calls.log"
    return max(log.stat().st_size - 1, 0) if log.exists() else 0


def test_serial_run_never_exceeds_the_cap(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=AGENT, test_budget=_TEST)
    log = pytester.path / "calls.log"
    for cap, trials, killed, unmeasured, score in (
        (5, 0, 0, 2, None),
        (12, 0, 0, 2, None),
        (17, 11, 1, 1, 100.0),
        (30, 13, 2, 0, 100.0),
    ):
        log.unlink(missing_ok=True)
        json_out = pytester.path / f"out_{cap}.json"
        result = pytester.runpytest("--clastogen", f"--clastogen-max-calls={cap}", f"--clastogen-json={json_out}")
        data = json.loads(json_out.read_text(encoding="utf-8"))
        assert result.ret == pytest.ExitCode.OK, f"cap={cap}"
        assert _trials(pytester) == trials <= cap, f"cap={cap}"
        assert data["counts"]["KILLED"] == killed, f"cap={cap}"
        assert data["counts"]["UNMEASURED"] == unmeasured, f"cap={cap}"
        assert data["mutation_score"] == score, f"cap={cap}"


def test_probe_needs_its_baseline_and_one_mutant_in_budget(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=AGENT, test_budget=_PROBE)
    log = pytester.path / "calls.log"
    for cap, trials, labelled in ((5, 0, False), (9, 0, False), (10, 10, True), (30, 15, True)):
        log.unlink(missing_ok=True)
        result = pytester.runpytest("--clastogen", "--clastogen-oracle", f"--clastogen-max-calls={cap}")
        assert _trials(pytester) == trials <= cap, f"cap={cap}"
        assert ("Probes labelled mutants" in result.stdout.str()) is labelled, f"cap={cap}"


def test_unmeasured_fails_the_run_only_with_fail_under(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=AGENT, test_budget=_TEST)
    lenient = pytester.runpytest("--clastogen", "--clastogen-max-calls=17")
    strict = pytester.runpytest("--clastogen", "--clastogen-max-calls=17", "--clastogen-fail-under=50")
    assert lenient.ret == pytest.ExitCode.OK
    assert strict.ret == pytest.ExitCode.TESTS_FAILED
    assert "1 mutant(s) unmeasured within --clastogen-max-calls" in strict.stdout.str()


def test_xdist_gives_each_worker_a_share_of_the_cap(pytester: pytest.Pytester, subprocess_env: None) -> None:
    pytester.makepyfile(agent=AGENT, test_budget=_TEST)
    json_out = pytester.path / "out.json"
    args = ("--clastogen", "--clastogen-max-calls=14", f"--clastogen-json={json_out}", "-n", "2", "--dist", "loadfile")
    result = pytester.runpytest_subprocess(*args)
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert result.ret == pytest.ExitCode.OK, result.stdout.str()
    assert _trials(pytester) == 0
    assert data["counts"]["UNMEASURED"] == 2


def test_worker_count_and_max_calls_below_workers(pytester: pytest.Pytester, subprocess_env: None) -> None:
    # In-process validation of _workers and workers > limit UsageError.
    for dist, tx, expected in (
        ("no", ["2*popen"], 0),
        ("load", [], 0),
        ("load", ["2*popen"], 2),
        ("load", ["popen", "popen"], 2),
    ):
        cfg = Mock(spec=pytest.Config)
        options = {"dist": dist, "tx": tx, "--clastogen-max-calls": 1, "--clastogen-fail-under": None}
        cfg.getoption.side_effect = options.get
        cfg.getvalue.side_effect = options.get
        assert validation._workers(cfg) == expected, f"dist={dist}, tx={tx}"
        if expected > 1:
            with pytest.raises(pytest.UsageError, match=f"below the {expected} xdist workers"):
                validation._validate_options(cfg, enabled=True)

    pytester.makepyfile(agent=AGENT, test_budget=_TEST)
    for extra in (("-n", "2"), ("--tx", "2*popen", "--dist", "load")):
        result = pytester.runpytest_subprocess("--clastogen", "--clastogen-max-calls=1", *extra)
        assert result.ret == pytest.ExitCode.USAGE_ERROR, extra
        assert "below the 2 xdist workers" in result.stderr.str(), extra

    no_dist = pytester.runpytest_subprocess("--clastogen", "--clastogen-max-calls=1", "--tx", "popen", "--tx", "popen")
    assert no_dist.ret == pytest.ExitCode.OK


def test_option_bounds_boundaries_and_inert_warnings(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=AGENT, test_budget=_TEST)

    res = pytester.runpytest("--clastogen", "--clastogen-max-calls=0")
    assert res.ret == pytest.ExitCode.USAGE_ERROR
    assert "--clastogen-max-calls must be at least 1" in res.stderr.str()

    for value in ("nan", "inf", "-5", "100.5"):
        res = pytester.runpytest("--clastogen", f"--clastogen-fail-under={value}")
        assert res.ret == pytest.ExitCode.USAGE_ERROR, value
        assert "--clastogen-fail-under must be between 0 and 100" in res.stderr.str(), value

    for value in ("0", "100"):
        res = pytester.runpytest("--clastogen", f"--clastogen-fail-under={value}")
        assert res.ret == pytest.ExitCode.OK, f"{value}: {res.stdout.str()}{res.stderr.str()}"

    inert = pytester.runpytest("--clastogen-fail-under=0", "--clastogen-json=r.json")
    assert inert.ret == pytest.ExitCode.OK
    inert.stdout.fnmatch_lines(["*--clastogen-fail-under, --clastogen-json has no effect without --clastogen*"])

    # Invalid thresholds still fail even when --clastogen is omitted, after emitting the inert warning.
    cfg = Mock(spec=pytest.Config, option=Mock(clastogen_fail_under=-1))
    cfg.getoption.side_effect = {"--clastogen": False, "--clastogen-fail-under": -1}.get
    with pytest.raises(pytest.UsageError, match="fail-under"):
        plugin.pytest_configure(cfg)
    cfg.issue_config_time_warning.assert_called_once()
