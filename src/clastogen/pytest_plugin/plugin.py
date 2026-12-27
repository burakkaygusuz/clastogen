from collections.abc import Generator
from dataclasses import MISSING, fields
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import pytest

from clastogen.core.config import ClastogenParams, ClastogenPluginState, TrialBudget
from clastogen.core.custom_mutants import load_custom_mutants
from clastogen.core.models import MutantStatus, MutationSummary
from clastogen.core.suppressions import load_suppressions
from clastogen.execution.checks import run_oracle
from clastogen.execution.runner import run_mutation
from clastogen.execution.trial import expected_to_fail, run_trial, soft_failed
from clastogen.pytest_plugin.records import _RECORDS_KEY, Records, _RecordCollector
from clastogen.pytest_plugin.validation import (
    _check_clastogen_dir,
    _check_marker,
    _check_nested_clastogen_dirs,
    _count_target_tests,
    _is_xdist_worker,
    _parse_marker,
    _preflight,
    _validate_marked_items,
    _validate_options,
)
from clastogen.reporting import terminal
from clastogen.reporting.html import render_html
from clastogen.reporting.render import render_json, render_markdown
from clastogen.reporting.scoring import below_threshold, summarize

STATE_KEY = pytest.StashKey[ClastogenPluginState]()
ERROR_KEY = pytest.StashKey[str]()
_WORKERS_STARTED = pytest.StashKey[int]()

_REPORTS = (
    ("--clastogen-json", render_json, "Write JSON for automated review."),
    ("--clastogen-html", render_html, "Write a self-contained HTML report."),
    ("--clastogen-md", render_markdown, "Write a Markdown summary for CI."),
)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("clastogen", "Prompt mutation testing")
    group.addoption(
        "--clastogen",
        action="store_true",
        help="Check marked tests against changed prompts. Add --collect-only to preview costs.",
    )
    group.addoption("--clastogen-oracle", action="store_true", help="Run behavior probes on each mutant.")
    group.addoption(
        "--clastogen-max-calls", type=int, metavar="N", help="Limit extra test calls to N, split across xdist workers."
    )
    group.addoption(
        "--clastogen-fail-under", type=float, metavar="MIN_SCORE", help="Fail below this mutation score (0-100)."
    )
    for option, _, description in _REPORTS:
        group.addoption(option, metavar="PATH", help=description)


def pytest_configure(config: pytest.Config) -> None:
    """Registers the marker and builds the plugin state: suppressions, custom mutants and the call budget, split across xdist workers."""
    arguments = ", ".join(f.name if f.default is MISSING else f"{f.name}={f.default}" for f in fields(ClastogenParams))
    config.addinivalue_line(
        "markers",
        f"clastogen({arguments}): Run Clastogen on target prompt; oracle_samples=N makes the test a behavior probe.",
    )
    enabled = bool(config.getoption("--clastogen"))
    limit = _validate_options(config, enabled)
    if not enabled:
        return
    if limit is not None and _is_xdist_worker(config):
        limit = getattr(config, "workerinput", {})["clastogen_budget"]
    _check_clastogen_dir(config)
    state = ClastogenPluginState(
        suppressed_mutants=load_suppressions(config.rootpath),
        custom_mutants=load_custom_mutants(config.rootpath),
        budget=TrialBudget(limit),
    )
    config.stash[STATE_KEY] = state
    if not _is_xdist_worker(config):
        config.pluginmanager.register(_RecordCollector(state), "clastogen-record-collector")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    """Runs the mutation loop after the real test passed; a failing test propagates from the yield untouched."""
    marker = item.get_closest_marker("clastogen") if item.config.getoption("--clastogen", False) else None
    if not marker:
        return (yield)
    if isinstance(item, pytest.Function) and "subtests" in item.fixturenames:
        raise pytest.UsageError(
            f"Test '{item.nodeid}' uses the subtests fixture, which Clastogen cannot rerun as a trial."
        )
    res = yield

    if soft_failed(item.config) or expected_to_fail(item):
        return res

    params, prompt_text = _parse_marker(item, marker)
    state = item.config.stash[STATE_KEY]
    trial = partial(run_trial, item)
    if params.oracle_samples is None:
        run = run_mutation(item.nodeid, trial, params, prompt_text, state)
        records = Records(
            baselines=run.baselines,
            executions=run.executions,
            constraints=run.constraints,
            unmutated=run.unmutated,
            tests={params.target: state.tests.get(params.target, 1)},
            targets=[params.target],
        )
    elif item.config.getoption("--clastogen-oracle", False):
        probe = run_oracle(item.nodeid, trial, params, params.oracle_samples, prompt_text, state)
        records = Records(oracle=probe.labels, probe_gaps=probe.gaps, targets=[params.target])
    else:
        # Still record that a marked probe ran so terminal summary emits the --clastogen-oracle hint.
        records = Records()
    item.user_properties.append((_RECORDS_KEY, records.to_payload()))
    return res


def _allocate_worker_budget(config: pytest.Config, limit: int, workers: int) -> int:
    """Grants each initial worker an equal share of limit; crash-replacement workers receive 0."""
    started = config.stash.get(_WORKERS_STARTED, 0)
    config.stash[_WORKERS_STARTED] = started + 1
    return limit // workers if started < workers else 0


class _XdistNode(Protocol):
    config: pytest.Config
    workerinput: dict[str, Any]


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node: _XdistNode) -> None:
    if not node.config.getoption("--clastogen", False):
        return
    workers = node.workerinput["workercount"]
    node.workerinput["clastogen_repeats"] = workers if node.config.option.dist == "each" else 1
    limit = node.config.getoption("--clastogen-max-calls", None)
    if limit is not None:
        node.workerinput["clastogen_budget"] = _allocate_worker_budget(node.config, limit, workers)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if (message := item.stash.get(ERROR_KEY, None)) is not None:
        raise pytest.UsageError(message)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Validate the selected tests once. Read prompts again at runtime after fixture setup."""
    config = session.config
    state = config.stash.get(STATE_KEY, None)
    if state is None:
        return
    is_worker = _is_xdist_worker(config)
    try:
        marked = _validate_marked_items(session.items)
        repeats = getattr(config, "workerinput", {}).get("clastogen_repeats", 1) if is_worker else 1
        state.tests = _count_target_tests(marked, repeats)
        _check_nested_clastogen_dirs(config, {m.item.path.parent for m in marked})
        for m in marked:
            _check_marker(m.item, m.params, state)
        if not is_worker:
            _preflight(config, state, marked)
    except pytest.UsageError as exc:
        if not is_worker:
            raise
        # An exception during xdist collection crashes the controller. Fail at setup instead.
        for item in session.items:
            if item.get_closest_marker("clastogen"):
                item.stash[ERROR_KEY] = str(exc)


def _write_report(path: str, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _failure_reasons(summary: MutationSummary, fail_under: float | None) -> list[str]:
    """All session-level Clastogen failures: fail-under missed, mutant errors, and (with fail-under) unmeasured mutants."""
    reasons: list[str] = []
    if fail_under is not None and below_threshold(summary, fail_under):
        detail = "no measurable mutants" if summary.score is None else f"score {summary.score:.1f}%"
        reasons.append(f"Clastogen fail-under {fail_under:.1f}%: FAILED ({detail})")
    if errors := summary.counts[MutantStatus.ERROR]:
        reasons.append(f"Clastogen: {errors} mutant error(s)")
    if fail_under is not None and (unmeasured := summary.counts[MutantStatus.UNMEASURED]):
        reasons.append(f"Clastogen: {unmeasured} mutant(s) unmeasured within --clastogen-max-calls")
    return reasons


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Computes the mutation summary once, then exports JSON/HTML/Markdown and enforces --clastogen-fail-under from it."""
    state = session.config.stash.get(STATE_KEY, None)
    if (
        state is None
        or state.summary is not None
        or _is_xdist_worker(session.config)
        or session.config.option.collectonly
    ):
        return
    state.baselines.sort(key=lambda b: b.test_id)
    state.executions.sort(key=lambda r: (r.mutant_id, r.test_id))
    summary = summarize(
        state.executions, state.constraints, state.oracle, state.unmutated, state.tests, state.probe_gaps
    )
    state.summary = summary

    problems: list[str] = []
    for option, render, _ in _REPORTS:
        if path := session.config.getoption(option, None):
            try:
                _write_report(path, render(summary, state.executions, state.baselines))
            except OSError as exc:
                problems.append(f"cannot write {option} {path}: {exc}")

    if session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
        problems.extend(_failure_reasons(summary, session.config.getoption("--clastogen-fail-under", None)))
    if not problems:
        return
    message = "; ".join(problems)
    if session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    prev = session.shouldfail
    session.shouldfail = f"{prev}; {message}" if isinstance(prev, str) and prev else message


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, exitstatus: int, config: pytest.Config) -> None:
    """Renders the terminal summary from the session-wide MutationSummary computed in sessionfinish."""
    state = config.stash.get(STATE_KEY, None)
    if state is None:
        return
    if config.option.collectonly:
        terminal.write_preview(terminalreporter, state.preview)
        return
    if state.summary is None:
        return

    terminal.write(terminalreporter, state, state.summary)
