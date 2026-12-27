import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import assert_never

from clastogen.core.config import ClastogenParams, ClastogenPluginState, RunPlan
from clastogen.core.exceptions import TrialError, TrialSkipped
from clastogen.core.models import (
    BASELINE_RUNS,
    BUDGET_EXHAUSTED,
    CANARY_RUNS,
    MIN_BASELINE_P0,
    BaselineRecord,
    BaselineState,
    CustomMutant,
    ErrorKind,
    Mutant,
    MutantExecution,
    MutantStatus,
)
from clastogen.execution.checks import _BASELINE_UNSTABLE, _apply_canary, measure_baseline
from clastogen.mutation.injection import inject_prompt
from clastogen.mutation.mutator import PromptMutator
from clastogen.stats.sprt import SPRT, fixed_sample_size
from clastogen.stats.types import Decision, SPRTConfig

logger = logging.getLogger(__name__)


def _execution(
    test_id: str,
    mutant: Mutant,
    status: MutantStatus,
    sample_count: int | None = None,
    llr: float | None = None,
    error: str | None = None,
    error_kind: ErrorKind | None = None,
    fixed_n: int | None = None,
) -> MutantExecution:
    return MutantExecution(
        test_id=test_id,
        target=mutant.target_symbol,
        mutant_id=mutant.id,
        description=mutant.description,
        operator_name=mutant.operator_name,
        original_snippet=mutant.original_snippet,
        mutated_snippet=mutant.mutated_snippet,
        status=status,
        sample_count=sample_count,
        llr=llr,
        error=error,
        error_kind=error_kind,
        fixed_n=fixed_n,
        rules=mutant.rules,
    )


def _evaluate_mutant(test_id: str, trial: Callable[[], bool], mutant: Mutant, sprt: SPRT) -> MutantExecution:
    """Runs the SPRT with the mutant injected; clastogen-side failures and unexpected test errors become ERROR."""
    try:
        with inject_prompt(mutant.target_symbol, mutant.mutated_prompt):
            res = sprt.run_evaluator(trial)
    except TrialSkipped:
        logger.debug("Mutant [%s] SKIPPED in test '%s'", mutant.id, test_id)
        return _execution(test_id, mutant, MutantStatus.SKIPPED)
    except TrialError as exc:
        logger.warning("Mutant [%s] ERROR in test '%s': %s", mutant.id, test_id, exc)
        return _execution(test_id, mutant, MutantStatus.ERROR, error=str(exc), error_kind=exc.kind)

    status = MutantStatus(res.decision.value)
    logger.debug(
        "Mutant [%s] %s (%d runs, LLR=%.2f) in test '%s'",
        mutant.id,
        status,
        res.sample_count,
        res.cumulative_llr,
        test_id,
    )
    fixed = fixed_sample_size(sprt.config)
    return _execution(
        test_id, mutant, status, res.sample_count, res.cumulative_llr, fixed_n=fixed[0] if fixed else None
    )


def plan_test(
    test_id: str,
    params: ClastogenParams,
    prompt_text: str,
    suppressed: set[str],
    with_oracle: bool,
    custom: Sequence[CustomMutant],
) -> RunPlan:
    """Worst case of a marked test, from the mutants run_mutation or run_oracle would generate, without running them.

    A normal test runs the 9 extra baseline trials only with p0 unset, the canary trials and up to max_steps trials per
    mutant, all only with a mutant to test. A probe runs only with with_oracle, and then samples trials on the original
    prompt and on each mutant. The original test call is not counted, and a kill by an earlier test can only lower
    these numbers.
    """
    mutator = PromptMutator(params.target, custom)
    mutants = mutator.generate_mutants(prompt_text, max_mutants=params.max_mutants)
    suppressed_count = sum(m.id in suppressed for m in mutants)
    pending = len(mutants) - suppressed_count
    if params.oracle_samples is not None:
        if not with_oracle or not pending:
            return RunPlan(test_id=test_id, target=params.target, rules=(), mutants=0, suppressed=0, calls=0)
        return RunPlan(
            test_id=test_id,
            target=params.target,
            rules=(),
            mutants=pending,
            suppressed=suppressed_count,
            calls=params.oracle_samples * (1 + pending),
        )
    rules = tuple(mutator.extract_candidate_rules(prompt_text))
    calls = _baseline_calls(params) + CANARY_RUNS + pending * params.max_steps if pending else 0
    return RunPlan(
        test_id=test_id, target=params.target, rules=rules, mutants=pending, suppressed=suppressed_count, calls=calls
    )


def _baseline_calls(params: ClastogenParams) -> int:
    return BASELINE_RUNS - 1 if params.p0 is None else 0


def kill_possible(params: ClastogenParams, tests: int) -> bool:
    """True when max_steps failed trials make the SPRT kill in the worst case: the given p0, or the lowest p0 of an
    accepted baseline (kill evidence per failure rises with p0), with alpha split over the tests of the target as
    run_mutation does."""
    p0 = params.p0 if params.p0 is not None else MIN_BASELINE_P0
    sprt = SPRT(
        SPRTConfig.from_absolute_drop(
            p0=p0, delta=params.delta, alpha=params.alpha / tests, beta=params.beta, max_steps=params.max_steps
        )
    )
    return sprt.run_evaluator(lambda: False).decision is Decision.KILLED


def _baseline_rejected(test_id: str, mutants: Sequence[Mutant], baseline: BaselineRecord) -> list[MutantExecution]:
    """Records the mutants a broken or flaky baseline left unmeasured, so a kill by another test takes precedence."""
    match baseline.state:
        case BaselineState.SKIPPED:
            status, reason = MutantStatus.SKIPPED, baseline.error
        case BaselineState.ERRORED:
            status, reason = MutantStatus.ERROR, f"baseline: {baseline.error}"
        case BaselineState.UNSTABLE:
            status, reason = MutantStatus.SKIPPED, _BASELINE_UNSTABLE
        case BaselineState.STABLE:
            raise ValueError("cannot reject mutants for a stable baseline")
        case _:
            assert_never(baseline.state)
    return [_execution(test_id, m, status, error=reason, error_kind=baseline.error_kind) for m in mutants]


def _unmeasured(test_id: str, mutants: Sequence[Mutant]) -> list[MutantExecution]:
    return [_execution(test_id, m, MutantStatus.UNMEASURED, error=BUDGET_EXHAUSTED) for m in mutants]


def _partition_mutants(
    test_id: str, mutants: Sequence[Mutant], state: ClastogenPluginState
) -> tuple[list[MutantExecution], list[Mutant]]:
    """Splits generated mutants into suppressed records and pending mutants, omitting any already killed."""
    suppressed: list[MutantExecution] = []
    pending: list[Mutant] = []
    for mutant in mutants:
        if mutant.id in state.killed_mutants:
            continue
        if mutant.id in state.suppressed_mutants:
            suppressed.append(_execution(test_id, mutant, MutantStatus.SUPPRESSED))
        else:
            pending.append(mutant)
    return suppressed, pending


@dataclass(frozen=True, kw_only=True)
class MutationRun:
    """What run_mutation found for one marked test.

    constraints are the (target, rule) pairs of the prompt whether or not a mutant was made for them; unmutated are the
    (target, sentence) pairs that rule discovery skipped.
    """

    baselines: list[BaselineRecord]
    executions: list[MutantExecution]
    constraints: list[tuple[str, str]]
    unmutated: list[tuple[str, str]]


def run_mutation(
    test_id: str, trial: Callable[[], bool], params: ClastogenParams, prompt_text: str, state: ClastogenPluginState
) -> MutationRun:
    """Mutates the target prompt and runs the SPRT on every mutant not yet killed or suppressed.

    Records newly killed mutants in state so later tests skip them.
    """
    params = replace(params, alpha=params.alpha / state.tests.get(params.target, 1))
    mutator = PromptMutator(params.target, state.custom_mutants)
    constraints = [(params.target, rule) for rule in mutator.extract_candidate_rules(prompt_text)]
    unmutated = [(params.target, s) for s in mutator.extract_unmatched_sentences(prompt_text)]
    mutants = mutator.generate_mutants(prompt_text, max_mutants=params.max_mutants)
    suppressed, pending = _partition_mutants(test_id, mutants, state)
    if not pending:
        return MutationRun(baselines=[], executions=suppressed, constraints=constraints, unmutated=unmutated)

    mutant_and_canary_calls = params.max_steps + CANARY_RUNS
    if not state.budget.fits(_baseline_calls(params) + mutant_and_canary_calls):
        return MutationRun(
            baselines=[],
            executions=suppressed + _unmeasured(test_id, pending),
            constraints=constraints,
            unmutated=unmutated,
        )

    trial = state.budget.wrap(trial)
    baselines: list[BaselineRecord] = []
    if params.p0 is None:
        baseline, config = measure_baseline(test_id, trial, params)
        baselines.append(baseline)
        if config is None:
            rejected = _baseline_rejected(test_id, pending, baseline)
            return MutationRun(
                baselines=baselines, executions=suppressed + rejected, constraints=constraints, unmutated=unmutated
            )
    else:
        config = SPRTConfig.from_absolute_drop(
            p0=params.p0, delta=params.delta, alpha=params.alpha, beta=params.beta, max_steps=params.max_steps
        )
    sprt = SPRT(config)
    evaluated: list[MutantExecution] = []
    for i, mutant in enumerate(pending):
        if not state.budget.fits(mutant_and_canary_calls):
            evaluated.extend(_unmeasured(test_id, pending[i:]))
            break
        evaluated.append(_evaluate_mutant(test_id, trial, mutant, sprt))
    final_evaluated = _apply_canary(trial, params, evaluated, state.budget)
    state.killed_mutants.update(e.mutant_id for e in final_evaluated if e.status == MutantStatus.KILLED)
    return MutationRun(
        baselines=baselines, executions=suppressed + final_evaluated, constraints=constraints, unmutated=unmutated
    )
