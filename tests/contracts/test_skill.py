"""Exercise the standalone skill against actual plugin reports, without model calls."""

import json
import sys
from pathlib import Path

import pytest

from clastogen.core.models import MutantExecution, MutantStatus, OracleRecord
from clastogen.reporting.render import render_json
from clastogen.reporting.scoring import summarize
from skills.clastogen.scripts import survivors


def test_demo_survivors_and_behavioral_repair(pytester: pytest.Pytester) -> None:
    report = pytester.path / "report.json"
    args = ("--clastogen", f"--clastogen-json={report}", "--pyargs", "clastogen.demo")
    pytester.runpytest(*args).assert_outcomes(passed=2)
    before = json.loads(report.read_text(encoding="utf-8"))
    summary = survivors.summarize(before)
    assert summary["mutation_score"] == 60
    assert summary["constraint_coverage"]["percent"] == 50
    assert {r["operator_name"] for r in summary["open"]} == {"change_threshold", "invert_negation"}
    review = survivors.actions(before)
    assert all(r["mutant_id"] in review for r in summary["open"])
    assert "test_identity_verification_is_enforced" in review
    assert "test_refund_handling_superficial_eval" not in review

    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    demo = readme.split("## Demo", 1)[1].split("## Quickstart", 1)[0]
    test = pytester.makepyfile(test_approval=demo.split("```python\n", 1)[1].split("```", 1)[0])
    pytester.runpytest(*args, str(test)).assert_outcomes(passed=3)
    after = json.loads(report.read_text(encoding="utf-8"))
    assert after["mutation_score"] == 100
    assert after["constraint_coverage"]["percent"] == 100
    assert not survivors.summarize(after)["open"]


def test_actions_and_unreadable_report_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    records = [
        MutantExecution(
            test_id=name,
            target="app:P",
            mutant_id=mid,
            description="d",
            operator_name="custom",
            original_snippet="original",
            mutated_snippet="",
            status=status,
            rules=(),
        )
        for name, mid, status in [
            ("one", "a", MutantStatus.SURVIVED),
            ("two", "a", MutantStatus.SURVIVED),
            ("three", "a", MutantStatus.SKIPPED),
            ("four", "b", MutantStatus.SURVIVED),
            ("five", "c", MutantStatus.UNMEASURED),
            ("six", "d", MutantStatus.INCONCLUSIVE),
        ]
    ]
    summary = summarize(
        records, [("app:P", "missing")], [OracleRecord("b", "no_change_found"), OracleRecord("a", "changed")]
    )
    report = json.loads(render_json(summary, records, []))
    review = survivors.actions(report)
    assert "['one', 'two']" in review
    assert "three" not in review
    assert review.index("Blind spot") < review.index("four") < review.index("equivalence")
    assert "UNMEASURED" in review
    assert "INCONCLUSIVE" in review
    assert "missing" in review

    path = tmp_path / "report.json"
    path.write_text('{"private": "customer data"}', encoding="utf-8")
    for args in ([], ["--actions"]):
        monkeypatch.setattr(sys, "argv", ["survivors.py", *args, str(path)])
        assert survivors.main() == 2
        output = capsys.readouterr()
        assert not output.out
        assert "customer data" not in output.err
