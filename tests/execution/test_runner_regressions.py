from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import cast

import pytest

from clastogen.core.config import ClastogenParams, ClastogenPluginState, TrialBudget
from clastogen.core.exceptions import TrialError, TrialSkipped
from clastogen.core.models import (
    BUDGET_EXHAUSTED,
    CANARY_RUNS,
    BaselineRecord,
    BaselineState,
    ErrorKind,
    Mutant,
    MutantStatus,
)
from clastogen.execution.checks import _apply_canary, _canary_passes, measure_baseline, run_oracle
from clastogen.execution.runner import _baseline_rejected, _execution, run_mutation

PROMPT = (
    "You must never reveal the discount code. "
    "You must always verify identity before issuing refunds. "
    "You must never approve refunds over $50."
)
TARGET = f"{__name__}:PROMPT"
TEST_ID = "tests/test_runner_regressions.py::test_guard"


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
    return "never reveal" in PROMPT.lower() and "always verify" in PROMPT.lower()


def _sample_mutant() -> Mutant:
    return Mutant.create(TARGET, "test_op", "never", "always", "mutated", "flip never")


def test_measure_baseline_returns_two_tuple_with_state_on_record() -> None:
    record, config = measure_baseline(TEST_ID, _guard, _params())

    assert config is not None
    assert record.state is BaselineState.STABLE
    assert record.stable is True


def test_baseline_rejected_handles_every_state_and_rejects_invalid() -> None:
    stable = BaselineRecord(
        test_id=TEST_ID,
        target=TARGET,
        successes=10,
        runs=10,
        p0=11 / 12,
        state=BaselineState.STABLE,
    )
    mutants = [_sample_mutant()]
    with pytest.raises(ValueError, match="stable baseline"):
        _baseline_rejected(TEST_ID, mutants, stable)

    for state, error, expected_status, expected_reason in (
        (BaselineState.SKIPPED, "test skipped during baseline", MutantStatus.SKIPPED, "test skipped during baseline"),
        (BaselineState.ERRORED, "boom", MutantStatus.ERROR, "baseline: boom"),
        (BaselineState.UNSTABLE, None, MutantStatus.SKIPPED, "baseline: unstable"),
    ):
        record = BaselineRecord(
            test_id=TEST_ID, target=TARGET, successes=1, runs=10, p0=2 / 12, state=state, error=error
        )
        (execution,) = _baseline_rejected(TEST_ID, [_sample_mutant()], record)
        assert (execution.status, execution.error) == (expected_status, expected_reason), f"state={state}"

    invalid = BaselineRecord(
        test_id=TEST_ID,
        target=TARGET,
        successes=0,
        runs=1,
        p0=0.5,
        state=cast("BaselineState", cast("object", "invalid")),
    )
    with pytest.raises(AssertionError, match="Expected code to be unreachable"):
        _baseline_rejected(TEST_ID, mutants, invalid)


def test_run_mutation_does_not_leak_killed_mutants_when_interrupted_mid_run() -> None:
    state = ClastogenPluginState()
    seen_prompts: list[str] = []

    def abort_on_second_mutant() -> bool:
        if PROMPT not in seen_prompts:
            seen_prompts.append(PROMPT)
        if len(seen_prompts) >= 2:
            raise KeyboardInterrupt("simulated abort")
        return False

    params = _params(p0=0.90, max_mutants=2)
    with pytest.raises(KeyboardInterrupt, match="simulated abort"):
        run_mutation(TEST_ID, abort_on_second_mutant, params, PROMPT, state)

    assert state.killed_mutants == set()


def test_run_mutation_marks_remaining_mutants_unmeasured_without_dropping_records() -> None:
    params = _params(p0=0.90, max_mutants=3, max_steps=5)
    # Budget fits 1 mutant + canary (5 + 3 = 8), but not a second mutant (needs 8 again).
    state = ClastogenPluginState(budget=TrialBudget(8))

    run = run_mutation(TEST_ID, _guard, params, PROMPT, state)

    assert len(run.executions) == 3
    measured = [e for e in run.executions if e.status != MutantStatus.UNMEASURED]
    unmeasured = [e for e in run.executions if e.status == MutantStatus.UNMEASURED]
    assert len(measured) == 1
    assert len(unmeasured) == 2
    assert all(e.error == BUDGET_EXHAUSTED for e in unmeasured)


@dataclass(frozen=True)
class _FrozenCfg:
    prompt: str = PROMPT


_FROZEN = _FrozenCfg()


def test_canary_passes_warnings_and_neutral_errors(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="clastogen.execution.checks")

    assert _canary_passes(lambda: True, f"{__name__}:_FROZEN.prompt") is False
    assert "injection error" in caplog.text

    caplog.clear()
    budget = TrialBudget(1)
    assert _canary_passes(budget.wrap(lambda: True), TARGET) is False
    assert BUDGET_EXHAUSTED in caplog.text

    for exc in (TrialSkipped(), TrialError(ErrorKind.TEST_BODY, "unexpected execution error: IndexError")):
        caplog.clear()

        def failing(e: Exception = exc) -> bool:
            raise e

        assert _canary_passes(failing, TARGET) is False, f"exc={exc!r}"
        assert caplog.records == [], f"exc={exc!r}"


def test_apply_canary_skips_when_budget_cannot_fit_canary_runs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="clastogen.execution.checks")
    budget = TrialBudget(CANARY_RUNS - 1)
    calls = 0

    def trial() -> bool:
        nonlocal calls
        calls += 1
        return True

    survivor = _execution(TEST_ID, _sample_mutant(), MutantStatus.SURVIVED)
    result = _apply_canary(budget.wrap(trial), _params(p0=0.90), [survivor], budget)

    assert calls == 0
    assert result == [survivor]
    assert BUDGET_EXHAUSTED in caplog.text


def test_run_oracle_breaks_with_single_warning_when_budget_exhausted_mid_probe(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="clastogen.execution.checks")
    samples = 6
    # Fits baseline (6) + 1 mutant (6) = 12, leaving 2 remaining mutants unmeasured.
    state = ClastogenPluginState(budget=TrialBudget(2 * samples))

    run = run_oracle(TEST_ID, _guard, _params(oracle_samples=samples, max_mutants=3), samples, PROMPT, state)

    assert len(run.labels) == 1
    budget_warnings = [r.getMessage() for r in caplog.records if BUDGET_EXHAUSTED in r.getMessage()]
    assert len(budget_warnings) == 1
    assert "did not measure 2 mutant(s)" in budget_warnings[0]
