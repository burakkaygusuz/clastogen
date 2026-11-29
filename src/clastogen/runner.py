import logging
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace

from clastogen.exceptions import TrialError, TrialSkipped
from clastogen.models import (
    BASELINE_RUNS,
    CANARY_RUNS,
    MIN_BASELINE_P0,
    MIN_BASELINE_RATE,
    BaselineRecord,
    BaselineState,
    Behavior,
    ClastogenParams,
    ClastogenPluginState,
    CustomMutant,
    Mutant,
    MutantExecution,
    MutantStatus,
    OracleRecord,
    RecordsPayload,
    RunPlan,
)
from clastogen.mutation.http_hook import rewrite_requests
from clastogen.mutation.injection import override_prompt, resolve_target
from clastogen.mutation.mutator import PromptMutator
from clastogen.stats.assertions import compare_pass_counts, drop_upper_bound
from clastogen.stats.sprt import SPRT, estimate_p0, fixed_sample_size
from clastogen.stats.types import Decision, SPRTConfig

logger = logging.getLogger(__name__)

_BASELINE_SKIPPED = "test skipped during baseline"
_BASELINE_UNSTABLE = "baseline: unstable"
_CANARY_PASSED = "canary: test passes with an empty prompt; read the prompt at call time, or assert on behavior that the prompt causes"
_BUDGET_EXHAUSTED = "max-calls budget exhausted"


def config_from_baseline(
    outcomes: Sequence[bool], *, delta: float, max_steps: int, alpha: float = 0.05, beta: float = 0.10
) -> SPRTConfig | None:
    """Builds the SPRT config from baseline outcomes, or None when the raw pass rate is below MIN_BASELINE_RATE."""
    if sum(outcomes) / len(outcomes) < MIN_BASELINE_RATE:
        return None
    return SPRTConfig.from_absolute_drop(
        p0=estimate_p0(outcomes), delta=delta, alpha=alpha, beta=beta, max_steps=max_steps
    )


def measure_baseline(
    test_id: str, trial: Callable[[], bool], params: ClastogenParams
) -> tuple[BaselineRecord, BaselineState, SPRTConfig | None]:
    """Reruns the passing test to estimate p0; the config is None unless the state is STABLE."""
    outcomes = [True]
    state = BaselineState.STABLE
    error: str | None = None
    for _ in range(BASELINE_RUNS - 1):
        try:
            outcomes.append(trial())
        except TrialSkipped:
            state, error = BaselineState.SKIPPED, _BASELINE_SKIPPED
            break
        except TrialError as exc:
            logger.exception("Baseline trial failed for test '%s'", test_id)
            state, error = BaselineState.ERRORED, str(exc)
            break

    config = None
    if state is BaselineState.STABLE:
        config = config_from_baseline(
            outcomes, delta=params.delta, max_steps=params.max_steps, alpha=params.alpha, beta=params.beta
        )
        if config is None:
            state = BaselineState.UNSTABLE
    if state is BaselineState.UNSTABLE:
        logger.warning(
            "Baseline rejected (%d/%d passed, minimum %.0f%%) for test '%s' targeting '%s'.",
            sum(outcomes),
            len(outcomes),
            MIN_BASELINE_RATE * 100,
            test_id,
            params.target,
        )
    elif state is not BaselineState.STABLE:
        logger.warning(
            "Baseline %s for test '%s' targeting '%s': %s", state.value.lower(), test_id, params.target, error
        )
    record = BaselineRecord(
        test_id=test_id,
        target=params.target,
        successes=sum(outcomes),
        runs=len(outcomes),
        p0=estimate_p0(outcomes),
        state=state,
        error=error,
    )
    return record, state, config


def _execution(
    test_id: str,
    mutant: Mutant,
    status: MutantStatus,
    sample_count: int | None = None,
    llr: float | None = None,
    error: str | None = None,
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
        fixed_n=fixed_n,
        rules=mutant.rules,
    )


def _inject(stack: ExitStack, target: str, prompt: str) -> None:
    """Patches the prompt in for the life of stack, as an attribute and in httpx requests; a failure becomes a TrialError."""
    try:
        stack.enter_context(rewrite_requests(getattr(*resolve_target(target)), prompt))
        stack.enter_context(override_prompt(target, prompt))
    except Exception as exc:
        raise TrialError(f"prompt injection failed: {type(exc).__name__}") from exc


def _evaluate_mutant(test_id: str, trial: Callable[[], bool], mutant: Mutant, sprt: SPRT) -> MutantExecution:
    """Runs the SPRT with the mutant injected; clastogen-side failures and unexpected test errors become ERROR."""

    try:
        with ExitStack() as stack:
            _inject(stack, mutant.target_symbol, mutant.mutated_prompt)
            res = sprt.run_evaluator(trial)
    except TrialSkipped:
        logger.debug("Mutant [%s] SKIPPED in test '%s'", mutant.id, test_id)
        return _execution(test_id, mutant, MutantStatus.SKIPPED)
    except TrialError as exc:
        logger.exception("Mutant [%s] ERROR in test '%s'", mutant.id, test_id)
        return _execution(test_id, mutant, MutantStatus.ERROR, error=str(exc))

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
            return RunPlan(test_id, params.target, (), 0, 0, 0)
        return RunPlan(test_id, params.target, (), pending, suppressed_count, params.oracle_samples * (1 + pending))
    rules = tuple(mutator.extract_candidate_rules(prompt_text))
    calls = _baseline_calls(params) + CANARY_RUNS + pending * params.max_steps if pending else 0
    return RunPlan(test_id, params.target, rules, pending, suppressed_count, calls)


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


def _canary_passes(trial: Callable[[], bool], target: str) -> bool:
    """True when the test passes every run on an empty prompt; a crash or skip there proves nothing and is not a pass."""
    try:
        with ExitStack() as stack:
            _inject(stack, target, "")
            return all(trial() for _ in range(CANARY_RUNS))
    except (TrialSkipped, TrialError):
        return False


def _apply_canary(
    trial: Callable[[], bool], params: ClastogenParams, evaluated: list[MutantExecution]
) -> list[MutantExecution]:
    """Turns the survivors of a test that killed nothing into ERROR when it also passes on an empty prompt.

    A kill already proves the test depends on the prompt, so the canary runs only without one.
    """
    unproven = (MutantStatus.SURVIVED, MutantStatus.INCONCLUSIVE)
    if (
        any(e.status == MutantStatus.KILLED for e in evaluated)
        or not any(e.status in unproven for e in evaluated)
        or not _canary_passes(trial, params.target)
    ):
        return evaluated
    return [
        replace(e, status=MutantStatus.ERROR, error=_CANARY_PASSED, sample_count=None, llr=None, fixed_n=None)
        if e.status in unproven
        else e
        for e in evaluated
    ]


def _baseline_rejected(
    test_id: str, mutants: Sequence[Mutant], state: BaselineState, error: str | None
) -> list[MutantExecution]:
    """Records the mutants a broken or flaky baseline left unmeasured, so a kill by another test takes precedence."""
    if state is BaselineState.SKIPPED:
        status, reason = MutantStatus.SKIPPED, None
    elif state is BaselineState.ERRORED:
        status, reason = MutantStatus.ERROR, f"baseline: {error}"
    else:
        status, reason = MutantStatus.SKIPPED, _BASELINE_UNSTABLE
    return [_execution(test_id, m, status, error=reason) for m in mutants]


@dataclass(frozen=True)
class MutationRun:
    """What run_mutation found for one marked test.

    constraints are the [target, rule] pairs of the prompt whether or not a mutant was made for them; unmutated are the
    [target, sentence] pairs that rule discovery skipped.
    """

    baselines: list[BaselineRecord]
    executions: list[MutantExecution]
    constraints: list[list[str]]
    unmutated: list[list[str]]


def run_mutation(
    test_id: str, trial: Callable[[], bool], params: ClastogenParams, prompt_text: str, state: ClastogenPluginState
) -> MutationRun:
    """Mutates the target prompt and runs the SPRT on every mutant not yet killed or suppressed.

    Records newly killed mutants in state so later tests skip them.
    """
    params = replace(params, alpha=params.alpha / state.tests.get(params.target, 1))
    mutator = PromptMutator(params.target, state.custom_mutants)
    constraints = [[params.target, rule] for rule in mutator.extract_candidate_rules(prompt_text)]
    unmutated = [[params.target, s] for s in mutator.extract_unmatched_sentences(prompt_text)]
    mutants = mutator.generate_mutants(prompt_text, max_mutants=params.max_mutants)
    mutants = [m for m in mutants if m.id not in state.killed_mutants]

    executions = [_execution(test_id, m, MutantStatus.SUPPRESSED) for m in mutants if m.id in state.suppressed_mutants]
    pending = [m for m in mutants if m.id not in state.suppressed_mutants]
    if not pending:
        return MutationRun([], executions, constraints, unmutated)

    if not state.budget.fits(_baseline_calls(params) + params.max_steps + CANARY_RUNS):
        unmeasured = [_execution(test_id, m, MutantStatus.UNMEASURED, error=_BUDGET_EXHAUSTED) for m in pending]
        return MutationRun([], executions + unmeasured, constraints, unmutated)

    baselines: list[BaselineRecord] = []
    if params.p0 is None:
        baseline, baseline_state, config = measure_baseline(test_id, trial, params)
        baselines.append(baseline)
        if config is None:
            rejected = _baseline_rejected(test_id, pending, baseline_state, baseline.error)
            return MutationRun(baselines, executions + rejected, constraints, unmutated)
    else:
        config = SPRTConfig.from_absolute_drop(
            p0=params.p0, delta=params.delta, alpha=params.alpha, beta=params.beta, max_steps=params.max_steps
        )
    sprt = SPRT(config)
    evaluated: list[MutantExecution] = []
    for mutant in pending:
        if not state.budget.fits(params.max_steps + CANARY_RUNS):
            evaluated.append(_execution(test_id, mutant, MutantStatus.UNMEASURED, error=_BUDGET_EXHAUSTED))
            continue
        execution = _evaluate_mutant(test_id, trial, mutant, sprt)
        if execution.status == MutantStatus.KILLED:
            state.killed_mutants.add(mutant.id)
        evaluated.append(execution)
    return MutationRun(baselines, executions + _apply_canary(trial, params, evaluated), constraints, unmutated)


def _sample(test_id: str, trial: Callable[[], bool], samples: int, mutant: Mutant | None = None) -> list[bool] | None:
    """Runs the trial samples times, on the mutant's prompt if given; None when it cannot be measured."""
    try:
        with ExitStack() as stack:
            if mutant:
                _inject(stack, mutant.target_symbol, mutant.mutated_prompt)
            return [trial() for _ in range(samples)]
    except (TrialSkipped, TrialError) as exc:
        where = f" on mutant [{mutant.id}]" if mutant else ""
        logger.warning("Probe '%s' not measured%s: %s", test_id, where, exc)
        return None


def _label(baseline_passes: int, candidate_passes: int, samples: int, params: ClastogenParams) -> Behavior:
    """Classifies a mutant from probe counts: changed on a significant drop of at least delta, suspected when the bound cannot rule one out."""
    res = compare_pass_counts(baseline_passes, candidate_passes, samples, confidence=1 - params.alpha)
    threshold = params.delta - 1e-9
    if res.regressed and res.baseline_rate - res.candidate_rate >= threshold:
        return "changed"
    if drop_upper_bound(baseline_passes, candidate_passes, samples, params.alpha) >= threshold:
        return "suspected"
    return "no_change_found"


def run_oracle(
    test_id: str,
    trial: Callable[[], bool],
    params: ClastogenParams,
    samples: int,
    prompt_text: str,
    state: ClastogenPluginState,
) -> list[OracleRecord]:
    """Runs a probe on the original prompt and on every unsuppressed mutant; a mutant it cannot measure gets no record.

    Mutants another test already killed are labelled too, and every probe is judged alone at its own alpha, so adding
    a probe never lowers a label. A drop the test is too weak to call is suspected, not unchanged.
    """
    mutants = PromptMutator(params.target, state.custom_mutants).generate_mutants(prompt_text, params.max_mutants)
    mutants = [m for m in mutants if m.id not in state.suppressed_mutants]
    if not mutants:
        return []
    if not state.budget.fits(2 * samples):
        logger.warning("Probe '%s' not measured: %s", test_id, _BUDGET_EXHAUSTED)
        return []
    baseline = _sample(test_id, trial, samples)
    if baseline is None:
        return []
    baseline_passes = sum(baseline)
    if baseline_passes / samples < MIN_BASELINE_RATE:
        logger.warning("Probe '%s' is flaky (%d/%d passed), not measured.", test_id, baseline_passes, samples)
        return []

    records: list[OracleRecord] = []
    for mutant in mutants:
        if not state.budget.fits(samples):
            logger.warning("Probe '%s' not measured on mutant [%s]: %s", test_id, mutant.id, _BUDGET_EXHAUSTED)
            continue
        if (candidate := _sample(test_id, trial, samples, mutant)) is not None:
            records.append(OracleRecord(mutant.id, _label(baseline_passes, sum(candidate), samples, params)))
    return records


def to_payload(
    baselines: Sequence[BaselineRecord] = (),
    executions: Sequence[MutantExecution] = (),
    constraints: Sequence[list[str]] = (),
    unmutated: Sequence[list[str]] = (),
    oracle: Sequence[OracleRecord] = (),
    tests: dict[str, int] | None = None,
    targets: Sequence[str] = (),
) -> RecordsPayload:
    return {
        "baselines": [{**asdict(b), "state": str(b.state)} for b in baselines],
        "executions": [{**asdict(r), "status": str(r.status)} for r in executions],
        "constraints": list(constraints),
        "unmutated": list(unmutated),
        "oracle": [asdict(o) for o in oracle],
        "tests": tests or {},
        "targets": list(targets),
    }
