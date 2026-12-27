"""Summarize a Clastogen JSON report: the score, the coverage and the mutants that need work.

Usage: python scripts/survivors.py [--actions] [REPORT]

REPORT is the file from --clastogen-json (default: clastogen.json).
Prints JSON by default, or a focused text review with --actions. Exit codes: 0 done, 2 report missing or not a Clastogen report.

Example:
  python scripts/survivors.py clastogen.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

OPEN_STATUSES = ("SURVIVED", "INCONCLUSIVE", "ERROR")


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    behavior = report.get("behavior") or {}
    labels = behavior.get("labels", {})
    return {
        "mutation_score": report["mutation_score"],
        "mutation_score_ci95": report["mutation_score_ci95"],
        "counts": report["counts"],
        "by_operator": report["by_operator"],
        "constraint_coverage": report["constraint_coverage"],
        "unmutated_sentences": report["unmutated_sentences"],
        "behavior_exposure_percent": behavior.get("exposure_percent"),
        "open": [
            {
                "mutant_id": r["mutant_id"],
                "status": r["status"],
                "operator_name": r["operator_name"],
                "behavior": labels.get(r["mutant_id"]),
                "error": r["error"],
                "original_snippet": r["original_snippet"],
                "mutated_snippet": r["mutated_snippet"],
            }
            for r in report["results"]
            if r["status"] in OPEN_STATUSES
        ],
    }


def actions(report: dict[str, Any]) -> str:
    """Join verdicts to their passing tests and probes without dumping the whole report."""
    from clastogen.core.models import MutantExecution, MutantStatus
    from clastogen.reporting.render import kill_hint
    from clastogen.reporting.scoring import execution_warning, survivor_tests

    coverage = report["constraint_coverage"]
    labels = report.get("behavior", {}).get("labels", {})
    lines = [f"Score {report['mutation_score']!r} | Constraint coverage {coverage['percent']!r}"]
    executions = [MutantExecution(**row) for row in report["executions"]]
    results = [MutantExecution(**row) for row in report["results"]]
    if (warning := execution_warning(results, executions)) is not None:
        lines.append(warning)
    passed = survivor_tests(executions)
    if not report["results"]:
        lines.append("No mutants. Check the selection, target and missed rules.")
    for r in results:
        status = MutantStatus(r.status)
        if status in (MutantStatus.KILLED, MutantStatus.SUPPRESSED):
            continue
        lines.append(f"{r.mutant_id!r} {status} {r.operator_name!r} {r.original_snippet!r} -> {r.mutated_snippet!r}")
        if status == MutantStatus.SURVIVED:
            lines.append(f"Passed in {passed.get(r.mutant_id, [])!r}")
            lines.append(kill_hint(r) or "Assert on the behavior changed by this mutant.")
            if label := labels.get(r.mutant_id):
                lines.append(
                    {
                        "changed": "Blind spot. Prioritize this behavior.",
                        "suspected": "Uncertain. Consider a more specific probe.",
                        "no_change_found": "The probe cannot establish equivalence.",
                    }[label]
                )
        elif status == MutantStatus.INCONCLUSIVE:
            lines.append("No decision. Sharpen the assertion or preview a larger max_steps.")
        elif status == MutantStatus.UNMEASURED:
            lines.append("Preview the trial budget before retrying.")
        elif bool(r.error):
            lines.append(f"Check the trial failure {r.error!r}.")
    lines.extend(
        f"Untested {rule['target']!r} {rule['rule']!r}. Check errors, suppressions and caps."
        for rule in coverage["rules"]
        if rule["status"] == "untested"
    )
    lines.extend(
        f"Review for a custom mutant {item['target']!r} {item['sentence']!r}" for item in report["unmutated_sentences"]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize a Clastogen JSON report.")
    parser.add_argument("report", nargs="?", default="clastogen.json", type=Path)
    parser.add_argument("--actions", action="store_true", help="Show next steps using the installed clastogen package.")
    args = parser.parse_args()
    path = args.report
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if args.actions:
            print(actions(report))
            return 0
        result = summarize(report)
    except ImportError:
        print("Run --actions in the test environment with Clastogen installed.", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Error: {path} is not a readable Clastogen report ({type(exc).__name__}).", file=sys.stderr)
        print("Run: pytest --clastogen --clastogen-json=clastogen.json", file=sys.stderr)
        return 2
    json.dump(result, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
