from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from clastogen.core.config import ClastogenParams, ClastogenPluginState, TrialBudget
from clastogen.core.exceptions import TrialError, TrialSkipped
from clastogen.core.models import BUDGET_EXHAUSTED, CANARY_RUNS, BaselineState, ErrorKind, MutantStatus
from clastogen.core.records import Records
from clastogen.execution.checks import _canary_passes, measure_baseline, run_oracle
from clastogen.execution.runner import run_mutation
from clastogen.reporting.html import _baselines_table
from clastogen.reporting.render import render_json
from clastogen.reporting.scoring import summarize

PROMPT = "You must never reveal the discount code. Keep the tone warm and friendly."
TARGET = f"{__name__}:PROMPT"
TEST_ID = "tests/test_app.py::test_guard"


def _params(
    *,
    max_mutants: int = 5,
    delta: float = 0.30,
    p0: float | None = None,
    max_steps: int = 20,
    alpha: float = 0.05,
    beta: float = 0.10,
    oracle_samples: int | None = None,
) -> ClastogenParams:
    return ClastogenParams(
        TARGET,
        max_mutants=max_mutants,
        delta=delta,
        p0=p0,
        max_steps=max_steps,
        alpha=alpha,
        beta=beta,
        oracle_samples=oracle_samples,
    )


def _guard() -> bool:
    return "never" in PROMPT.lower()


def _raising(exc: Exception) -> Callable[[], bool]:
    def trial() -> bool:
        raise exc

    return trial


def test_measure_baseline_states_and_skipped_report(caplog: pytest.LogCaptureFixture) -> None:
    record, config = measure_baseline(TEST_ID, _guard, _params())
    assert config is not None
    assert (record.successes, record.runs, record.stable, record.error) == (10, 10, True, None)
    assert record.state is BaselineState.STABLE

    outcomes = iter([False] * 4 + [True] * 5)
    record, config = measure_baseline(TEST_ID, lambda: next(outcomes), _params())
    assert config is None
    assert (record.successes, record.runs, record.stable, record.error) == (6, 10, False, None)
    assert record.state is BaselineState.UNSTABLE

    for exc, state, error in (
        (TrialSkipped(), BaselineState.SKIPPED, "test skipped during baseline"),
        (TrialError(ErrorKind.TEST_BODY, "boom"), BaselineState.ERRORED, "boom"),
    ):
        record, config = measure_baseline(TEST_ID, _raising(exc), _params())
        assert config is None
        assert (record.stable, record.error, record.state) == (False, error, state), f"exc={exc!r}"

    caplog.clear()
    record, _ = measure_baseline(TEST_ID, _raising(TrialSkipped()), _params())
    table = _baselines_table([record])
    assert ">SKIPPED<" in table
    assert ">ERROR<" not in table
    assert "rejected" not in caplog.text
    assert "Baseline skipped for test" in caplog.text

    skipped_report = json.loads(render_json(summarize([]), [], [record]))
    assert skipped_report["baselines"][0]["state"] == "SKIPPED"


def test_run_mutation_kills_and_splits_alpha() -> None:
    state = ClastogenPluginState()
    run = run_mutation(TEST_ID, _guard, _params(p0=0.9), PROMPT, state)
    assert run.baselines == []
    assert run.constraints == [(TARGET, "You must never reveal the discount code")]
    assert run.unmutated == [(TARGET, "Keep the tone warm and friendly.")]
    assert {e.status for e in run.executions} == {MutantStatus.KILLED}
    assert state.killed_mutants == {e.mutant_id for e in run.executions}

    original = PROMPT
    split_state = ClastogenPluginState(records=Records(tests={TARGET: 12}))
    executions = run_mutation(TEST_ID, lambda: original == PROMPT, _params(), PROMPT, split_state).executions
    assert {e.sample_count for e in executions} == {4}


COPY = PROMPT


def _http_guard() -> bool:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": "never" in json.loads(request.content)["system"].lower()})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ok: object = client.post("http://llm", json={"system": COPY}).json()["ok"]
    assert isinstance(ok, bool)
    return ok


def test_httpx_hook_reaches_a_prompt_copied_at_import_time() -> None:
    executions = run_mutation(TEST_ID, _http_guard, _params(p0=0.9), PROMPT, ClastogenPluginState()).executions

    assert MutantStatus.KILLED in {e.status for e in executions}
    assert not _canary_passes(_http_guard, TARGET)


def test_run_mutation_handles_broken_skipped_and_trial_errors() -> None:
    for trial, p0, expected in (
        (_raising(TrialError(ErrorKind.TEST_BODY, "boom")), None, (MutantStatus.ERROR, "baseline: boom")),
        (_raising(TrialSkipped()), None, (MutantStatus.SKIPPED, "test skipped during baseline")),
        (_raising(TrialError(ErrorKind.TEST_BODY, "boom")), 0.9, (MutantStatus.ERROR, "boom")),
    ):
        executions = run_mutation(TEST_ID, trial, _params(p0=p0), PROMPT, ClastogenPluginState()).executions
        assert executions
        assert {(e.status, e.error) for e in executions} == {expected}, f"p0={p0}, expected={expected}"
        kind = ErrorKind.TEST_BODY if expected[0] is MutantStatus.ERROR else None
        assert {e.error_kind for e in executions} == {kind}, f"p0={p0}, expected={expected}"


def test_run_mutation_marks_suppressed_mutants_without_running_them() -> None:
    ids = {
        e.mutant_id for e in run_mutation(TEST_ID, _guard, _params(p0=0.9), PROMPT, ClastogenPluginState()).executions
    }
    state = ClastogenPluginState(suppressed_mutants=ids)

    executions = run_mutation(
        TEST_ID, _raising(TrialError(ErrorKind.TEST_BODY, "never run")), _params(p0=0.9), PROMPT, state
    ).executions

    assert {(e.mutant_id, e.status) for e in executions} == {(i, MutantStatus.SUPPRESSED) for i in ids}


def test_oracle_puts_each_unsuppressed_mutant_in_one_label_or_gap() -> None:
    params = _params(oracle_samples=10)
    labelled = run_oracle(TEST_ID, _guard, params, 10, PROMPT, ClastogenPluginState())
    assert labelled.oracle
    assert {r.label for r in labelled.oracle} == {"changed"}
    assert labelled.probe_gaps == []

    ids = [r.mutant_id for r in labelled.oracle]
    never_run = _raising(TrialError(ErrorKind.TEST_BODY, "never run"))
    suppressed = run_oracle(TEST_ID, never_run, params, 10, PROMPT, ClastogenPluginState(suppressed_mutants=set(ids)))
    assert (suppressed.oracle, suppressed.probe_gaps) == ([], [])

    def broken_on_mutants() -> bool:
        if "never" not in PROMPT:
            raise TrialSkipped
        return True

    for trial, limit, reasons in (
        (_guard, 9, {BUDGET_EXHAUSTED}),
        (_guard, 20, {BUDGET_EXHAUSTED}),
        (_raising(TrialSkipped()), None, {"original prompt: test skipped"}),
        (_raising(TrialError(ErrorKind.TEST_BODY, "boom")), None, {"original prompt: boom"}),
        (lambda: False, None, {"original prompt: flaky, 0/10 passed"}),
        (broken_on_mutants, None, {"test skipped"}),
    ):
        run = run_oracle(TEST_ID, trial, params, 10, PROMPT, ClastogenPluginState(budget=TrialBudget(limit)))
        found = [r.mutant_id for r in run.oracle] + [m for g in run.probe_gaps for m in g.mutant_ids]
        assert sorted(found) == sorted(ids), reasons
        assert {g.reason for g in run.probe_gaps} == reasons


def test_budget_charges_an_interrupted_trial_and_blocks_the_next_call() -> None:
    spent = 0

    def trial() -> bool:
        nonlocal spent
        spent += 1
        raise TrialSkipped

    budget = TrialBudget(1)
    counted = budget.wrap(trial)

    with pytest.raises(TrialSkipped):
        counted()
    with pytest.raises(TrialError, match="budget exhausted"):
        counted()

    assert (spent, budget.remaining) == (1, 0)


def test_canary_error_keeps_the_completed_mutant_trials_in_call_totals() -> None:
    params = _params(max_mutants=1, p0=0.9, max_steps=5)
    state = ClastogenPluginState(budget=TrialBudget(params.max_steps + CANARY_RUNS))
    prompts = []

    def trial() -> bool:
        prompts.append(PROMPT)
        return True

    run = run_mutation("test", trial, params, PROMPT, state)
    (execution,) = run.executions
    summary = summarize(run.executions)

    assert execution.status is MutantStatus.ERROR
    assert execution.sample_count == params.max_steps == summary.calls
    assert execution.fixed_n == summary.fixed_calls
    assert summary.score is None
    assert state.budget.remaining == 0
    assert len(prompts) == params.max_steps + CANARY_RUNS
    assert prompts[-CANARY_RUNS:] == [""] * CANARY_RUNS


def test_probe_budget_spends_one_complete_baseline_and_one_complete_candidate() -> None:
    params = _params(max_mutants=2, oracle_samples=10)
    state = ClastogenPluginState(budget=TrialBudget(20))
    original = PROMPT
    prompts = []

    def trial() -> bool:
        prompts.append(PROMPT)
        return original == PROMPT

    (record,) = run_oracle("test", trial, params, 10, original, state).oracle

    assert record.label == "changed"
    assert len(prompts) == 20
    assert prompts[:10] == [original] * 10
    assert len(set(prompts[10:])) == 1
    assert prompts[10] != original
    assert state.budget.remaining == 0
