"""Self-contained HTML report renderer with inline SVG/CSS charts."""

from collections.abc import Sequence
from html import escape
from importlib.resources import files

from clastogen.core.models import (
    MIN_BASELINE_RATE,
    BaselineRecord,
    BaselineState,
    MutantExecution,
    MutantStatus,
    MutationSummary,
)
from clastogen.reporting import format as fmt
from clastogen.reporting import scoring

_OTHER_COLOR = "var(--other)"

_COLORS = {
    MutantStatus.KILLED: "var(--killed)",
    MutantStatus.SURVIVED: "var(--survived)",
    MutantStatus.INCONCLUSIVE: "var(--inconclusive)",
    MutantStatus.ERROR: "var(--error)",
    MutantStatus.SKIPPED: _OTHER_COLOR,
    MutantStatus.UNMEASURED: _OTHER_COLOR,
    MutantStatus.SUPPRESSED: "var(--suppressed)",
}

_BASELINE_BADGES = {
    BaselineState.STABLE: ("STABLE", "var(--killed)"),
    BaselineState.UNSTABLE: ("FLAKY", "var(--survived)"),
    BaselineState.SKIPPED: ("SKIPPED", _OTHER_COLOR),
    BaselineState.ERRORED: ("ERROR", "var(--error)"),
}

_CSS = files("clastogen").joinpath("reporting/report.css").read_text(encoding="utf-8")


def _badge(label: str, color: str) -> str:
    return f'<span class="badge" style="background:{color}">{escape(label)}</span>'


def _error(error: str | None) -> str:
    return f'<div class="err">{escape(error)}</div>' if error is not None else ""


def _cards(summary: MutationSummary) -> str:
    score = "N/A" if summary.score is None else f"{summary.score:.1f}%"
    interval = scoring.score_interval(summary)
    ci = "" if interval is None else f'<div class="l">Wilson 95% CI {interval[0]:.1f}%-{interval[1]:.1f}%</div>'
    bar = "".join(
        f'<span style="width:{summary.counts[s] / summary.total * 100:.2f}%;background:{_COLORS[s]}"></span>'
        for s in MutantStatus
        if summary.total and s in scoring.MEASURED
    )
    cards = [
        (
            f'<div class="card score"><div class="l">Mutation score</div><div class="n">{score}</div>{ci}'
            f'<div class="bar">{bar}</div></div>'
        ),
        f'<div class="card"><div class="l">Mutants</div><div class="n">{summary.total}</div></div>',
    ]
    cards += [
        f'<div class="card"><div class="l">{s.value.lower()}</div>'
        f'<div class="n" style="color:{_COLORS[s]}">{n}</div></div>'
        for s, n in summary.counts.items()
        if n
    ]
    return f'<div class="cards">{"".join(cards)}</div>'


def _donut(summary: MutationSummary) -> str:
    """Status distribution as SVG circle segments; r=15.915 makes the circumference 100 so dash lengths are percents."""
    arcs: list[str] = []
    legend: list[str] = []
    offset = 25.0
    for s, n in summary.counts.items():
        pct = n / summary.total * 100 if summary.total else 0.0
        if not n:
            continue
        arcs.append(
            f'<circle cx="21" cy="21" r="15.915" fill="none" stroke-width="6" style="stroke:{_COLORS[s]}" '
            f'stroke-dasharray="{pct:.3f} {100 - pct:.3f}" stroke-dashoffset="{offset:.3f}"/>'
        )
        legend.append(
            f'<li><span class="sw" style="background:{_COLORS[s]}"></span>{s.value.lower()}'
            f" <code>{n} · {pct:.0f}%</code></li>"
        )
        offset -= pct
    return (
        '<div class="donut"><svg viewBox="0 0 42 42" role="img" aria-label="Mutant status distribution">'
        '<circle cx="21" cy="21" r="15.915" fill="none" stroke-width="6" style="stroke:var(--line)"/>'
        f'{"".join(arcs)}<text x="21" y="22" text-anchor="middle" class="dn">{summary.total}</text>'
        '<text x="21" y="26.5" text-anchor="middle" class="dl">mutants</text></svg>'
        f'<ul class="legend">{"".join(legend)}</ul></div>'
    )


def _llr_chart(results: Sequence[MutantExecution]) -> str:
    measured = [(r, r.llr) for r in results if r.status in scoring.MEASURED and r.llr is not None]
    if not measured:
        return '<p class="empty">No measured mutants.</p>'
    scale = max(abs(llr) for _, llr in measured) or 1.0
    rows = "".join(
        f"<code>{escape(r.mutant_id)}</code>"
        f'<div class="track" title="{escape(r.description)}"><span style="{"left" if llr >= 0 else "right"}:50%;'
        f'width:{abs(llr) / scale * 50:.2f}%;background:{_COLORS[r.status]}"></span></div>'
        f"<code>{llr:+.2f} · {r.sample_count} runs</code>"
        for r, llr in measured
    )
    return (
        f'<div class="llr">{rows}</div>'
        '<p class="note">Cumulative SPRT log-likelihood ratio at the decision: right of center favours a broken '
        "prompt (KILLED), left favours an unchanged one (SURVIVED).</p>"
    )


def _matrix(results: Sequence[MutantExecution], executions: Sequence[MutantExecution]) -> str:
    tests = sorted({e.test_id for e in executions})
    if not tests or not results:
        return '<p class="empty">No mutant was evaluated by a test.</p>'
    cells = {(e.mutant_id, e.test_id): e.status for e in executions}
    head = "".join(f'<th title="{escape(t)}"><code>{escape(t.split("::")[-1])}</code></th>' for t in tests)
    rows: list[str] = []
    for r in results:
        tds: list[str] = []
        for t in tests:
            status = cells.get((r.mutant_id, t))
            if status is None:
                tds.append('<td class="cell none" title="not evaluated">·</td>')
            else:
                tds.append(
                    f'<td class="cell"><span class="sq" style="background:{_COLORS[status]}" '
                    f'title="{status.value}">{fmt.STATUS_LABELS[status][0]}</span></td>'
                )
        rows.append(f"<tr><td><code>{escape(r.mutant_id)}</code></td>{''.join(tds)}</tr>")
    return (
        f'<div class="scroll"><table class="matrix"><thead><tr><th>Mutant</th>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        '<p class="note">Each cell is what a test decided for a mutant; · means the test never ran it '
        "(for example because an earlier test had already killed it).</p>"
    )


def _test_names(test_ids: Sequence[str]) -> str:
    return "<br>".join(f'<code title="{escape(t)}">{escape(t.split("::")[-1])}</code>' for t in test_ids)


def _results_table(
    summary: MutationSummary, results: Sequence[MutantExecution], executions: Sequence[MutantExecution]
) -> str:
    if not results:
        return '<p class="empty">No mutants were evaluated.</p>'
    passed_in = scoring.survivor_tests(executions)

    def _behavior(mutant_id: str) -> str:
        label = fmt.behavior_label(summary, mutant_id)
        return f" <em>{escape(label)}</em>" if label is not None else ""

    def _hint(r: MutantExecution) -> str:
        hint = fmt.kill_hint(r)
        return f"<br><em>Assert: {escape(hint)}</em>" if hint is not None else ""

    rows = "".join(
        f"<tr><td>{_badge(r.status.value, _COLORS[r.status])}</td>"
        f"<td>{escape(r.description)}{_error(r.error)}<br><code>{escape(r.mutant_id)} · {escape(r.target)}</code>"
        f"{_behavior(r.mutant_id)}{_hint(r)}</td>"
        f'<td class="tests">{_test_names(fmt.tests_shown(r, passed_in))}</td>'
        + (
            f'<td class="num">{r.sample_count}</td><td class="num">{r.llr:+.2f}</td></tr>'
            if r.llr is not None
            else '<td class="num">&ndash;</td><td class="num">&ndash;</td></tr>'
        )
        for r in results
    )
    return (
        '<div class="scroll"><table><thead><tr><th>Status</th><th>Mutant</th><th>Tests</th><th>Runs</th><th>LLR</th>'
        f"</tr></thead><tbody>{rows}</tbody></table></div>"
        '<p class="note">Tests: the test that killed the mutant, or every test that still passed with it.</p>'
    )


def _baselines_table(baselines: Sequence[BaselineRecord]) -> str:
    if not baselines:
        return '<p class="empty">No baselines were recorded.</p>'

    def badge(b: BaselineRecord) -> str:
        if b.noisy:
            return _badge("NOISY", "var(--inconclusive)")
        return _badge(*_BASELINE_BADGES[b.state])

    rows = "".join(
        f"<tr><td>{badge(b)}</td>"
        f"<td><code>{escape(b.test_id)}</code>{_error(b.error)}</td><td><code>{escape(b.target)}</code></td>"
        f'<td class="num"><div class="rate"><span style="width:{b.successes / b.runs * 100 if b.runs else 0:.1f}%;'
        f'background:{"var(--killed)" if b.stable else "var(--survived)"}"></span>'
        f'<i style="left:{MIN_BASELINE_RATE * 100:.0f}%"></i></div>{b.successes}/{b.runs}</td>'
        f'<td class="num">{b.p0:.3f}</td></tr>'
        for b in baselines
    )
    return (
        "<table><thead><tr><th>Baseline</th><th>Test</th><th>Target</th><th>Passed</th><th>p0</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        f'<p class="note">The marker is the {MIN_BASELINE_RATE:.0%} minimum baseline pass rate; '
        "p0 is the Laplace estimate fed to the SPRT.</p>"
    )


def _coverage(summary: MutationSummary) -> str:
    lines = [
        escape(line)
        for line in (fmt.exposure_line(summary), fmt.operator_line(summary), fmt.coverage_line(summary))
        if line is not None
    ]
    html = f'<p class="note">{"<br>".join(lines)}</p>' if lines else ""
    if summary.rules:
        items = "".join(
            f"<li><code>{escape(r.rule)}</code> {escape(fmt.rule_line(r))}</li>"
            for r in scoring.weakest_first(summary.rules)
        )
        html += f'<h3>Rules</h3><p class="note">{escape(scoring.MERGE_NOTE)}</p><ul class="legend">{items}</ul>'
    if summary.unmutated:
        items = "".join(f"<li><code>{escape(sentence)}</code></li>" for _, sentence in summary.unmutated)
        html += f'<h3>Unmutated sentences</h3><ul class="legend">{items}</ul>'
    return html


def render_html(
    summary: MutationSummary, executions: Sequence[MutantExecution], baselines: Sequence[BaselineRecord]
) -> str:
    """Renders a self-contained HTML report with inline SVG/CSS charts and no external assets."""
    results = fmt.by_status(summary.results)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Clastogen Report</title><style>{_CSS}</style></head><body><main>"
        "<h1>Clastogen Mutation Testing Report</h1>"
        '<p class="sub">Score = killed / (killed + survived + inconclusive).</p>'
        f"{_error(scoring.execution_warning(results, executions))}{_cards(summary)}{_coverage(summary)}"
        f'<div class="charts"><div class="panel"><h3>Status distribution</h3>{_donut(summary)}</div>'
        f'<div class="panel"><h3>SPRT evidence per mutant</h3>{_llr_chart(results)}</div></div>'
        f"<h2>Kill matrix</h2>{_matrix(results, executions)}"
        f"<h2>Mutants</h2>{_results_table(summary, results, executions)}"
        f"<h2>Baselines</h2>{_baselines_table(baselines)}</main></body></html>"
    )
