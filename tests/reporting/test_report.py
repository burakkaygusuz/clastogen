from __future__ import annotations

import json

import pytest

from clastogen.core.models import (
    BaselineRecord,
    BaselineState,
    ErrorKind,
    MutantExecution,
    MutantStatus,
    OracleRecord,
    ProbeGap,
)
from clastogen.reporting.html import render_html
from clastogen.reporting.render import render_json, render_markdown
from clastogen.reporting.scoring import summarize


def _execution(test_id: str, mutant_id: str, status: MutantStatus, operator: str = "op") -> MutantExecution:
    return MutantExecution(
        test_id=test_id,
        target="app:PROMPT",
        mutant_id=mutant_id,
        description=f"mutant {mutant_id}",
        operator_name=operator,
        original_snippet="rule",
        mutated_snippet="RULE",
        status=status,
        error_kind=ErrorKind.TEST_BODY if status == MutantStatus.ERROR else None,
        sample_count=2,
        llr=1.0,
        rules=("rule",),
    )


def test_html_and_markdown_order_survivors_and_escape_text() -> None:
    executions = [
        _execution("t.py::test_a", "killed1", MutantStatus.KILLED),
        _execution("t.py::test_a", "survivor", MutantStatus.SURVIVED, operator="delete_constraint"),
        _execution("t.py::test_b", "survivor", MutantStatus.SURVIVED, operator="delete_constraint"),
        MutantExecution(
            test_id="t.py::test_a",
            target="app:PROMPT",
            mutant_id="pipe",
            description="a | b <!--\n<details> @team `x`",
            operator_name="op",
            original_snippet="rule",
            mutated_snippet="RULE",
            status=MutantStatus.KILLED,
            sample_count=2,
            llr=1.0,
            rules=("rule",),
        ),
    ]
    baselines = [
        BaselineRecord(
            test_id="t.py::test_flaky", target="app:PROMPT", successes=5, runs=10, p0=0.5, state=BaselineState.UNSTABLE
        ),
        BaselineRecord(
            test_id="t.py::test_noisy", target="app:PROMPT", successes=8, runs=10, p0=0.75, state=BaselineState.STABLE
        ),
    ]
    summary = summarize(executions)

    html = render_html(summary, executions, baselines)
    table = html[html.index("<h2>Mutants</h2>") :]
    assert table.index("mutant survivor") < table.index("mutant killed1")
    survivor_row = table[table.index("mutant survivor") : table.index("</tr>", table.index("mutant survivor"))]
    assert ">test_a</code><br><code" in survivor_row
    assert ">test_b</code>" in survivor_row
    assert "<em>Assert: The agent obeys the rule for an input that needs the rule.</em>" in survivor_row

    md = render_markdown(summary, executions, baselines)
    assert md.startswith("## Clastogen mutation testing\n")
    assert "Mutation Score: 66.7% (2 of 3 killed)" in md
    assert md.index("mutant survivor") < md.index("mutant killed1")
    assert (
        "| ✗ SURVIVED | `survivor` | ` mutant survivor Assert: The agent obeys the rule for an input that needs the rule. ` | ` test_a, test_b ` |"
        in md
    )
    assert "| `` a \\| b <!-- <details> @team `x` `` |" in md
    assert "Flaky tests (not mutated): ` test_flaky `" in md
    assert "Noisy baselines (false KILLs can exceed alpha): ` test_noisy `" in md


def test_reports_show_operator_rates_constraints_behavior_and_warnings() -> None:
    executions = [
        _execution("t.py::test_a", "m1", MutantStatus.KILLED),
        _execution("t.py::test_b", "m1", MutantStatus.ERROR),
        _execution("t.py::test_a", "m2", MutantStatus.SURVIVED),
    ]
    summary = summarize(
        executions,
        [("app:PROMPT", "rule"), ("app:PROMPT", "never <b>shared</b>")],
        oracle=[OracleRecord("m1", "changed"), OracleRecord("m2", "suspected")],
        probe_gaps=[
            ProbeGap(test_id="t.py::test_<p>", target="app:PROMPT", mutant_ids=ids, reason="test skipped")
            for ids in (("m1",), ("m2",), ("m2",))
        ],
    )

    html = render_html(summary, executions, [])
    md = render_markdown(summary, executions, [])
    for out in (html, md):
        assert "By operator: op 1/2 (50%)" in out
        assert "Constraint Coverage: 1 of 2 constraints killed (50.0%)" in out
        assert "test_b gave no verdict on 1 mutant(s): None" in out
    assert "<li><code>never &lt;b&gt;shared&lt;/b&gt;</code> untested: no measured mutant</li>" in html
    assert "| ` never <b>shared</b> ` | ` untested: no measured mutant ` |" in md
    assert "Probe test_&lt;p&gt; did not measure 2 mutant(s): test skipped" in html
    assert "` Probe test_<p> did not measure 2 mutant(s): test skipped `" in md
    assert "mutant m1 (behavior changed)" in md
    assert "mutant m2 (behavior suspected)" in md
    assert "<em>behavior changed</em>" in html
    assert "<em>behavior suspected</em>" in html


def test_reports_handle_empty_and_all_baseline_states() -> None:
    empty_md = render_markdown(summarize([]), [], [])
    assert "Calls:" not in empty_md
    assert "| Status | Mutant |" not in empty_md
    empty_html = render_html(summarize([]), [], [])
    for expected in (
        "default-src 'none'; style-src 'unsafe-inline'",
        "No mutant was evaluated by a test.",
        "No mutants were evaluated.",
        "No baselines were recorded.",
    ):
        assert expected in empty_html

    baselines = [
        BaselineRecord(
            test_id="t.py::test_ok", target="app:PROMPT", successes=10, runs=10, p0=0.917, state=BaselineState.STABLE
        ),
        BaselineRecord(
            test_id="t.py::test_noisy", target="app:PROMPT", successes=8, runs=10, p0=0.75, state=BaselineState.STABLE
        ),
        BaselineRecord(
            test_id="t.py::test_flaky", target="app:PROMPT", successes=5, runs=10, p0=0.5, state=BaselineState.UNSTABLE
        ),
        BaselineRecord(
            test_id="t.py::test_skip", target="app:PROMPT", successes=0, runs=0, p0=0.5, state=BaselineState.SKIPPED
        ),
        BaselineRecord(
            test_id="t.py::test_err",
            target="app:PROMPT",
            successes=0,
            runs=1,
            p0=0.333,
            state=BaselineState.ERRORED,
            error="boom",
            error_kind=ErrorKind.FIXTURE_RESET,
        ),
    ]
    html = render_html(summarize([]), [], baselines)
    for badge in ("STABLE", "NOISY", "FLAKY", "SKIPPED", "ERROR"):
        assert f">{badge}</span>" in html
    assert "boom" in html
    assert "width:0.0%" in html


def test_killed_mutant_shows_its_killer_not_the_tests_it_survived() -> None:
    executions = [
        _execution("t.py::test_killer", "mixed", MutantStatus.KILLED),
        _execution("t.py::test_bystander", "mixed", MutantStatus.SURVIVED),
    ]
    summary = summarize(executions)
    html = render_html(summary, executions, [])
    md = render_markdown(summary, executions, [])

    table = html[html.index("<h2>Mutants</h2>") : html.index("</table>", html.index("<h2>Mutants</h2>"))]
    assert "test_killer" in table
    assert "test_bystander" not in table
    unseen = render_html(
        summarize([*executions, other := _execution("t.py::test_killer", "x", MutantStatus.KILLED)]),
        [*executions, other],
        [],
    )
    assert unseen.count('title="not evaluated"') == 1
    assert "` test_killer `" in md
    assert "test_bystander" not in md


_RULE_EXECUTIONS = [
    _execution("t.py::test_b", "m1", MutantStatus.KILLED),
    _execution("t.py::test_a", "m1", MutantStatus.KILLED),
    _execution("t.py::test_a", "m2", MutantStatus.SURVIVED),
]
_RULE_SUMMARY = summarize(
    _RULE_EXECUTIONS,
    [("app:PROMPT", "rule"), ("app:PROMPT", "never leak"), ("app:PROMPT", "always greet")],
    unmutated=[("app:PROMPT", "Be friendly.")],
)


def test_markdown_and_html_render_per_rule_evidence_and_unmutated() -> None:
    md = render_markdown(_RULE_SUMMARY, _RULE_EXECUTIONS, [])
    assert md == (
        "## Clastogen mutation testing\n\n"
        "**Mutation Score: 50.0% (1 of 2 killed); Wilson 95% CI 9.5%-90.5%**\n\n"
        "Calls: 6 (a fixed-N test with the same error rates needs 6000: 99% fewer)\n\n"
        "By operator: op 1/2 (50%)\n\n"
        "Constraint Coverage: 1 of 3 constraints killed (33.3%); 0 survived or inconclusive, 2 untested\n\n"
        "Rules (A mutant is killed if any test kills it; a rule's mutants are those that were measured; the test named is the lowest test ID among the killers.)\n\n"
        "| Rule | Evidence |\n"
        "| --- | --- |\n"
        "| ` always greet ` | ` untested: no measured mutant ` |\n"
        "| ` never leak ` | ` untested: no measured mutant ` |\n"
        "| ` rule ` | ` killed: 1 of 2 mutants killed by test_a ` |\n\n"
        "Unmutated sentences (no rule keyword or number, so no rule-level mutant):\n\n"
        "- ` Be friendly. `\n\n"
        "| Status | Mutant | Change | Tests |\n"
        "| --- | --- | --- | --- |\n"
        "| ✗ SURVIVED | `m2` | ` mutant m2 ` | ` test_a ` |\n"
        "| ✓ KILLED | `m1` | ` mutant m1 ` | ` test_a ` |\n"
    )
    html = render_html(_RULE_SUMMARY, _RULE_EXECUTIONS, [])
    assert "<h3>Unmutated sentences</h3>" in html
    assert "<code>Be friendly.</code>" in html


def test_json_snapshot_of_per_rule_evidence_and_behavior() -> None:
    data = json.loads(render_json(_RULE_SUMMARY, _RULE_EXECUTIONS, []))
    assert "behavior" not in data
    assert data["by_operator"] == {"op": {"killed": 1, "measured": 2, "kill_rate": 50.0}}
    assert data["constraint_coverage"] == {
        "total": 3,
        "killed": 1,
        "survived": 0,
        "percent": pytest.approx(100 / 3),
        "merge_rule": "A mutant is killed if any test kills it; a rule's mutants are those that were measured; the test named is the lowest test ID among the killers.",
        "rules": [
            {"target": "app:PROMPT", "rule": "always greet", "killed": 0, "mutants": 0, "killed_by": None,
             "status": "untested"},
            {"target": "app:PROMPT", "rule": "never leak", "killed": 0, "mutants": 0, "killed_by": None,
             "status": "untested"},
            {"target": "app:PROMPT", "rule": "rule", "killed": 1, "mutants": 2, "killed_by": "t.py::test_a",
             "status": "killed"},
        ],
    }  # fmt: skip
    assert data["unmutated_sentences"] == [{"target": "app:PROMPT", "sentence": "Be friendly."}]

    probed = summarize(_RULE_EXECUTIONS, oracle=[OracleRecord("m1", "changed")])
    probed_data = json.loads(render_json(probed, _RULE_EXECUTIONS, []))
    assert probed_data["behavior"]["labels"] == {"m1": "changed"}
    assert probed_data["behavior"]["caught"] == 1
