"""Check the published support-desk evidence independently of current rule discovery."""

import json
from collections import Counter
from pathlib import Path


def test_recorded_verdicts_match_oracle_and_majority_rule() -> None:
    directory = Path(__file__).resolve().parents[2] / "benchmarks/support_desk/results/deepseek_deepseek-v4.1-flash"
    oracle = json.loads((directory / "oracle.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    assert oracle.keys() == summary["mutants"].keys()
    counts: Counter[str] = Counter()
    for mutant_id, labels in oracle.items():
        row = summary["mutants"][mutant_id]
        assert row["oracle_labels"] == labels
        assert row["runs"] == summary["runs"] == summary["provenance"]["repeats"]
        assert 0 <= row["killed"] <= row["runs"]
        killed = 2 * row["killed"] >= row["runs"]
        if len(set(labels)) > 1:
            verdict = "borderline"
        elif labels[0] is None:
            verdict = "unlabelled"
        elif labels[0]:
            verdict = "caught" if killed else "blind spot"
        else:
            verdict = "false kill" if killed else "equivalent"
        assert row["quadrant"] == verdict
        counts[verdict] += 1
    assert counts == summary["quadrants"]
