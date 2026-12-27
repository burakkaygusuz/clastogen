"""Markdown and JSON report renderers."""

import json
import re
from collections.abc import Sequence
from dataclasses import asdict

from clastogen.core.models import BaselineRecord, BaselineState, MutantExecution, MutationSummary
from clastogen.reporting.format import (
    STATUS_STYLES,
    behavior_label,
    by_status,
    calls_line,
    coverage_line,
    exposure_line,
    kill_hint,
    operator_line,
    probe_gap_lines,
    rule_line,
    score_line,
    tests_shown,
)
from clastogen.reporting.scoring import (
    MERGE_NOTE,
    execution_warning,
    exposure,
    operator_rates,
    score_interval,
    survivor_tests,
    weakest_first,
)


def _code(text: str) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    fence = "`" * (max(map(len, re.findall("`+", text)), default=0) + 1)
    return f"{fence} {text} {fence}"


def _markdown_table(summary: MutationSummary, executions: Sequence[MutantExecution]) -> list[str]:
    passed_in = survivor_tests(executions)
    rows = ["| Status | Mutant | Change | Tests |", "| --- | --- | --- | --- |"]
    for r in by_status(summary.results):
        tests = ", ".join(t.split("::")[-1] for t in tests_shown(r, passed_in))
        change = f"{r.description} [{r.error}]" if r.error is not None else r.description
        if (hint := kill_hint(r)) is not None:
            change += f" Assert: {hint}"
        if (label := behavior_label(summary, r.mutant_id)) is not None:
            change += f" ({label})"
        rows.append(f"| {STATUS_STYLES[r.status].label} | `{r.mutant_id}` | {_code(change)} | {_code(tests)} |")
    return rows


def render_markdown(
    summary: MutationSummary, executions: Sequence[MutantExecution], baselines: Sequence[BaselineRecord]
) -> str:
    """Renders a compact GitHub-flavored Markdown summary for job summaries and pull request comments."""
    lines = ["## Clastogen mutation testing", "", f"**{score_line(summary)}**"]
    if (warning := execution_warning(summary.results, executions)) is not None:
        lines += ["", warning]
    if (calls := calls_line(summary)) is not None:
        lines += ["", calls]
    gaps = map(_code, probe_gap_lines(summary))
    for line in (exposure_line(summary), operator_line(summary), coverage_line(summary), *gaps):
        if line is not None:
            lines += ["", line]
    if summary.rules:
        lines += ["", f"Rules ({MERGE_NOTE})", "", "| Rule | Evidence |", "| --- | --- |"]
        lines += [f"| {_code(r.rule)} | {_code(rule_line(r))} |" for r in weakest_first(summary.rules)]
    if summary.unmutated:
        lines += ["", "Unmutated sentences (no rule keyword or number, so no rule-level mutant):", ""]
        lines += [f"- {_code(sentence)}" for _, sentence in summary.unmutated]
    if flaky := [b.test_id.split("::")[-1] for b in baselines if b.state is BaselineState.UNSTABLE]:
        lines += ["", f"Flaky tests (not mutated): {', '.join(map(_code, flaky))}"]
    if noisy := [b.test_id.split("::")[-1] for b in baselines if b.noisy]:
        lines += ["", f"Noisy baselines (false KILLs can exceed alpha): {', '.join(map(_code, noisy))}"]
    if summary.results:
        lines += ["", *_markdown_table(summary, executions)]
    return "\n".join(lines) + "\n"


def render_json(
    summary: MutationSummary, executions: Sequence[MutantExecution], baselines: Sequence[BaselineRecord]
) -> str:
    """Renders the structured JSON report; the behavior section is present only when a probe labelled a mutant,
    and unmeasured_probes only when a probe could not."""
    report = {
        "mutation_score": summary.score,
        "mutation_score_ci95": score_interval(summary),
        "total_mutants": summary.total,
        "counts": {status.value: n for status, n in summary.counts.items()},
        "tests_per_target": summary.tests,
        "calls": summary.calls,
        "fixed_calls": summary.fixed_calls,
        "by_operator": {
            op: {"killed": k, "measured": n, "kill_rate": k / n * 100.0}
            for op, (k, n) in operator_rates(summary).items()
        },
        "constraint_coverage": {
            "total": summary.constraints_total,
            "killed": summary.constraints_killed,
            "survived": summary.constraints_survived,
            "percent": summary.coverage,
            "merge_rule": MERGE_NOTE,
            "rules": [{**asdict(r), "status": r.status} for r in summary.rules],
        },
        "unmutated_sentences": [{"target": t, "sentence": x} for t, x in summary.unmutated],
        "results": [asdict(r) for r in summary.results],
        "executions": [asdict(r) for r in executions],
        "baselines": [{**asdict(b), "stable": b.stable, "noisy": b.noisy} for b in baselines],
    }
    if (e := exposure(summary)) is not None:
        report["behavior"] = {**e, "labels": summary.behavior}
    if summary.probe_gaps:
        report["unmeasured_probes"] = [asdict(g) for g in summary.probe_gaps]
    return json.dumps(report, indent=2)
