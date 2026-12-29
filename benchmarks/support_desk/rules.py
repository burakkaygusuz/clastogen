"""Adds the per-rule evidence table to summary.md and summary.json from the recorded run_NN.json files, offline.

The runs were recorded by clastogen 0.8.0, which did not save the unmutated sentences, so that column is not
rebuilt. Rules are the original snippets of the rule operators (section and example mutants cover no single rule).

    PYTHONPATH=src uv run python benchmarks/support_desk/rules.py
"""

import json
from typing import NotRequired, TypedDict

import pi_client

from clastogen.core.models import MutantExecution, MutantStatus, RuleCoverage
from clastogen.reporting.scoring import MERGE_NOTE, summarize


class RecordedExecution(TypedDict):
    test_id: str
    target: str
    mutant_id: str
    description: str
    operator_name: str
    original_snippet: str
    mutated_snippet: str
    status: str
    sample_count: NotRequired[int | None]
    llr: NotRequired[float | None]
    error: NotRequired[str | None]
    fixed_n: NotRequired[int | None]


class RecordedResult(TypedDict):
    target: str
    original_snippet: str
    operator_name: str


class RecordedCoverage(TypedDict):
    killed: int
    total: int


class RecordedRun(TypedDict):
    executions: list[RecordedExecution]
    results: list[RecordedResult]
    constraint_coverage: RecordedCoverage


class RuleRow(TypedDict):
    rule: str
    mutants: list[int]
    killed: list[int]
    killed_by: list[str]


RESULTS = pi_client.RESULTS
HEADING = "## Per-rule evidence"
RULE_FREE_OPERATORS = ("delete_section", "delete_example")


def rule_rows(runs: list[RecordedRun]) -> list[RuleRow]:
    if not runs:
        return []
    per_run: list[dict[str, RuleCoverage]] = []
    for run in runs:
        executions = [
            MutantExecution(
                test_id=e["test_id"],
                target=e["target"],
                mutant_id=e["mutant_id"],
                description=e["description"],
                operator_name=e["operator_name"],
                original_snippet=e["original_snippet"],
                mutated_snippet=e["mutated_snippet"],
                status=MutantStatus(e["status"]),
                sample_count=e.get("sample_count"),
                llr=e.get("llr"),
                error=e.get("error"),
                fixed_n=e.get("fixed_n"),
                rules=() if e["operator_name"].startswith(RULE_FREE_OPERATORS) else (e["original_snippet"],),
            )
            for e in run["executions"]
            if e["status"] != MutantStatus.ERROR  # an error measures no rule, and old recordings lack its kind
        ]
        rules = {
            (r["target"], r["original_snippet"])
            for r in run["results"]
            if not r["operator_name"].startswith(RULE_FREE_OPERATORS)
        }
        summary = summarize(executions, rules)
        assert (summary.constraints_killed, summary.constraints_total) == (
            run["constraint_coverage"]["killed"],
            run["constraint_coverage"]["total"],
        )
        per_run.append({r.rule: r for r in summary.rules})
    rows: list[RuleRow] = []
    for rule in per_run[0]:
        covs = [p[rule] for p in per_run]
        rows.append(
            {
                "rule": rule,
                "mutants": [c.mutants for c in covs],
                "killed": [c.killed for c in covs],
                "killed_by": sorted({c.killed_by.split("::")[-1] for c in covs if c.killed_by is not None}),
            }
        )
    return sorted(rows, key=lambda r: (sum(r["killed"]) > 0, r["rule"]))


def markdown(rows: list[RuleRow], provenance: pi_client.Provenance) -> str:
    lines = [
        f"{HEADING} (clastogen {provenance['clastogen']}, commit `{provenance['git_commit'][:9]}`)",
        "",
        (
            "Rebuilt offline from the recorded run_01-05.json with the current report code; these are not results of a newer "
            f"clastogen version. {MERGE_NOTE} Columns list the 5 runs in order. `killed_by` is the lowest test ID among the killers in each run, "
            "joined over the runs. The unmutated sentences are not in these files (0.8.0 did not record them), so they are not listed."
        ),
        "",
        "| Rule | Mutants per run | Killed per run | killed_by |",
        "| --- | --- | --- | --- |",
    ]
    for r in rows:
        tests = ", ".join(r["killed_by"]) or "-"
        lines.append(
            f"| {r['rule']} | {'/'.join(map(str, r['mutants']))} | {'/'.join(map(str, r['killed']))} | {tests} |"
        )
    return "\n".join(lines) + "\n"


def recorded_runs() -> list[RecordedRun]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("run_*.json"))]


def main() -> None:
    runs = recorded_runs()
    if not runs:
        raise FileNotFoundError(f"No recorded run_*.json files found in {RESULTS}")
    document = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    rows = rule_rows(runs)
    document["rules"] = {"merge_rule": MERGE_NOTE, "rows": rows}
    pi_client.write_atomic(RESULTS / "summary.json", json.dumps(document, indent=2) + "\n")
    md = (RESULTS / "summary.md").read_text(encoding="utf-8").split(HEADING)[0].rstrip("\n")
    pi_client.write_atomic(RESULTS / "summary.md", md + "\n\n" + markdown(rows, document["provenance"]))


if __name__ == "__main__":
    main()
