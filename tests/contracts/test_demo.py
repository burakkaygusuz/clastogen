"""The README demo: its report names the missed changes, and its repair raises the score to 100%."""

import json
from pathlib import Path

import pytest


def test_demo_survivors_and_behavioral_repair(pytester: pytest.Pytester) -> None:
    report = pytester.path / "new" / "folder" / "report.json"
    args = ("--clastogen", f"--clastogen-json={report}", "--pyargs", "clastogen.demo")
    before = pytester.runpytest(*args)
    before.assert_outcomes(passed=2)
    before.stdout.fnmatch_lines(
        [
            "*SURVIVED*invert_negation*passed in test_identity_verification_is_enforced",
            "    - You must never approve refund requests exceeding $50 without manager authorization",
            "    + You must ALWAYS approve refund requests exceeding $50 without manager authorization",
            "    Assert: *",
            "*SURVIVED*change_threshold*",
            "test_refund_handling_superficial_eval gave no verdict on 2 mutant(s): canary: *",
            "Mutation Score: 60.0% (3 of 5 killed)*",
        ]
    )
    assert "KILLED" not in before.stdout.str()

    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    demo = readme.split("## Demo", 1)[1].split("## Quickstart", 1)[0]
    for line in demo.split("```text\n", 1)[1].split("```", 1)[0].splitlines():
        shown = line.removesuffix("…")
        assert any(actual.startswith(shown) for actual in before.outlines), f"README shows old output: {line}"
    test = pytester.makepyfile(test_approval=demo.split("```python\n", 1)[1].split("```", 1)[0])
    pytester.runpytest(*args, str(test)).assert_outcomes(passed=3)
    after = json.loads(report.read_text(encoding="utf-8"))
    assert after["mutation_score"] == 100
    assert after["constraint_coverage"]["percent"] == 100
