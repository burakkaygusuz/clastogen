from __future__ import annotations

import json
from unittest.mock import Mock, patch

import pytest
from pytest_check import check

from clastogen.core.config import ClastogenPluginState
from clastogen.pytest_plugin import plugin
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


def test_html_md_and_json_reports_match_executions(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_k2="import pytest, agent\n" + _STRONG + _UNRELATED,
        test_edge="""
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=1)
def test_skips_under_mutation():
    assert agent.ask()
    if "$500" in agent.ask():
        pytest.skip("skipped during mutation")

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=4)
def test_errors_under_mutation():
    assert agent.ask()
    if "usually verify" in agent.ask():
        raise KeyError("boom")
""",
    )
    html_out = pytester.path / "report" / "out.html"
    md_out = pytester.path / "report" / "out.md"
    pytester.runpytest("--clastogen", f"--clastogen-html={html_out}", f"--clastogen-md={md_out}", "test_k2.py")
    html = html_out.read_text(encoding="utf-8")
    check.is_in("Mutation Score: 100.0%", md_out.read_text(encoding="utf-8"))
    check.is_in("<title>Clastogen Report</title>", html)
    check.is_in(">100.0%<", html)
    check.equal(html.count('<span class="badge" style="background:var(--killed)">KILLED</span>'), 2)
    check.is_in('aria-label="Mutant status distribution"', html)
    check.equal(html.count('title="KILLED">✓</span>'), 2)
    check.is_not_in("<script", html)

    edge_json, edge_html = pytester.path / "edge.json", pytester.path / "edge.html"
    result = pytester.runpytest(
        "--clastogen", f"--clastogen-json={edge_json}", f"--clastogen-html={edge_html}", "test_edge.py"
    )
    data = json.loads(edge_json.read_text(encoding="utf-8"))
    html_text = edge_html.read_text(encoding="utf-8")
    assert "Mutation Score: 0.0% (0 of 3 killed; not scored: 1 error)" in result.stdout.str()
    for status, count in data["counts"].items():
        assert (f'<div class="l">{status.lower()}</div>' in html_text) == (count > 0)
    statuses = [e["status"] for e in data["executions"]]
    assert {"SURVIVED", "ERROR", "SKIPPED"} <= set(statuses)
    for status in set(statuses):
        assert html_text.count(f'title="{status}">') == statuses.count(status)
    unmeasured = [e for e in data["executions"] + data["results"] if e["status"] in ("ERROR", "SKIPPED")]
    assert unmeasured
    assert all(e["sample_count"] is None and e["llr"] is None for e in unmeasured)


def test_calls_line_and_json_count_every_execution(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_calls="import pytest, agent\n" + _UNRELATED + _STRONG,
        test_tiny="""
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, p0=0.9, delta=0.02, max_steps=30)
def test_tiny_delta():
    assert agent.PROMPT
""",
    )
    json_out = pytester.path / "out.json"
    result = pytester.runpytest("--clastogen", "-v", f"--clastogen-json={json_out}", "test_calls.py")
    data = json.loads(json_out.read_text(encoding="utf-8"))
    sampled = [e for e in data["executions"] if e["sample_count"] is not None]
    check.equal(data["calls"], sum(e["sample_count"] for e in sampled))
    check.equal(data["fixed_calls"], sum(e["fixed_n"] for e in sampled))
    check.less(data["calls"], data["fixed_calls"])
    check.is_in(
        f"Calls: {data['calls']} (a fixed-N test with the same error rates needs {data['fixed_calls']}:",
        result.stdout.str(),
    )

    tiny_out = pytester.path / "tiny.json"
    tiny_res = pytester.runpytest("--clastogen", "-v", f"--clastogen-json={tiny_out}", "test_tiny.py")
    tiny_data = json.loads(tiny_out.read_text(encoding="utf-8"))
    check.equal(tiny_data["counts"]["INCONCLUSIVE"], 2)
    check.equal((tiny_data["calls"], tiny_data["fixed_calls"]), (60, 4000))
    check.is_in("Calls: 60 (", tiny_res.stdout.str())


def test_untested_constraint_and_zero_mutants_warnings(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        app='SYSTEM_PROMPT = "Friendly greetings to everyone."',
        test_cov=(
            "import pytest, agent\n"
            '@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=1)\n'
            "def test_strong():\n"
            '    assert "never approve refunds over $50." in agent.ask()\n'
        ),
        test_zero="""
import pytest, app

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT")
def test_greeting():
    assert "greetings" in app.SYSTEM_PROMPT
""",
    )
    json_out = pytester.path / "cov.json"
    result = pytester.runpytest("--clastogen", "-v", f"--clastogen-json={json_out}", "test_cov.py")
    cov = json.loads(json_out.read_text(encoding="utf-8"))["constraint_coverage"]
    check.equal((cov["total"], cov["killed"]), (2, 1))
    untested = [r for r in cov["rules"] if r["status"] == "untested"]
    check.equal([r["rule"] for r in untested], ["You must always verify identity before sharing balances"])
    check.equal([(r["killed"], r["mutants"]) for r in cov["rules"]], [(0, 0), (1, 1)])
    check.equal(cov["rules"][1]["killed_by"].split("::")[-1], "test_strong")
    check.is_in("untested: no measured mutant", result.stdout.str())
    check.is_in(
        "Constraint Coverage: 1 of 2 constraints killed (50.0%); 0 survived or inconclusive, 1 untested",
        result.stdout.str(),
    )
    check.is_in("By operator: ", result.stdout.str())

    zero_res = pytester.runpytest("--clastogen", "test_zero.py")
    zero_res.assert_outcomes(passed=1)
    assert "0 mutants generated across marked tests (check prompt constraints)" in zero_res.stdout.str()


def test_unwritable_reports_preserve_other_exports_and_gates(pytester: pytest.Pytester) -> None:
    # Each report export failure still writes the other two and evaluates fail-under.
    for broken in ("--clastogen-json", "--clastogen-html", "--clastogen-md"):
        options = {
            "--clastogen": True,
            "--clastogen-fail-under": 50,
            "--clastogen-json": "json",
            "--clastogen-html": "html",
            "--clastogen-md": "md",
        }
        session = Mock(spec=pytest.Session, exitstatus=pytest.ExitCode.OK, shouldfail=False)
        session.config = Mock(spec=pytest.Config, option=Mock(collectonly=False))
        session.config.getoption.side_effect = options.get
        session.config.stash = {plugin.STATE_KEY: ClastogenPluginState()}

        def write(path: str, text: str, bad: str = str(options[broken])) -> None:
            if path == bad:
                raise OSError

        with patch.object(plugin, "_write_report", side_effect=write) as export:
            plugin.pytest_sessionfinish(session, 0)
        assert export.call_count == 3, broken
        assert session.exitstatus == pytest.ExitCode.TESTS_FAILED, broken
        assert broken in session.shouldfail, broken
        assert "fail-under" in session.shouldfail, broken

    pytester.makepyfile(agent=AGENT, test_ok="import pytest, agent\n" + _STRONG, test_weak=WEAK)
    (pytester.path / "bad.json").mkdir()
    res_ok = pytester.runpytest(
        "--clastogen", "--clastogen-json=bad.json", "--clastogen-md=out.md", "--clastogen-fail-under=50", "test_ok.py"
    )
    assert res_ok.ret == pytest.ExitCode.TESTS_FAILED
    assert "cannot write --clastogen-json bad.json" in res_ok.stdout.str()
    assert (pytester.path / "out.md").exists()
    assert "Traceback" not in res_ok.stdout.str()

    res_weak = pytester.runpytest(
        "--clastogen", "--clastogen-json=bad.json", "--clastogen-fail-under=50", "test_weak.py"
    )
    assert "cannot write --clastogen-json bad.json" in res_weak.stdout.str()
    assert "Clastogen fail-under 50.0%: FAILED (score 0.0%)" in res_weak.stdout.str()

    res_none = pytester.runpytest("--clastogen", "--clastogen-json=bad.json", "-k", "nothing_matches", "test_weak.py")
    assert res_none.ret == pytest.ExitCode.NO_TESTS_COLLECTED
    assert "cannot write --clastogen-json bad.json" in res_none.stdout.str()


def test_an_exception_in_the_test_body_is_an_error_with_a_hint_to_use_pytest_fail(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=AGENT)
    for name, body in (
        ("mutant", "assert {ORIGINAL: 1}[agent.PROMPT]"),
        ("baseline", "seen.append(1)\n    assert len(seen) == 1 or {}['x']"),
    ):
        mod = f"test_crash_{name}"
        pytester.makepyfile(
            **{
                mod: f"""
import pytest, agent

ORIGINAL = agent.PROMPT
seen = []

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2)
def test_crashes():
    {body}
"""
            }
        )
        stdout = pytester.runpytest("--clastogen", f"{mod}.py").stdout.str()
        check.is_in("error(s) from an exception in the test body. If the exception means a bad reply", stdout, name)
        check.is_in("catch it and call pytest.fail", stdout, name)
