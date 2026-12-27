import logging
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace

from clastogen.core.config import ClastogenParams, ClastogenPluginState, TrialBudget
from clastogen.core.exceptions import TrialError, TrialSkipped
from clastogen.core.models import (
    BASELINE_RUNS,
    BUDGET_EXHAUSTED,
    CANARY_RUNS,
    MIN_BASELINE_RATE,
    BaselineRecord,
    BaselineState,
    Behavior,
    ErrorKind,
    Mutant,
    MutantExecution,
    MutantStatus,
    OracleRecord,
    ProbeGap,
)
from clastogen.mutation.injection import inject_prompt
from clastogen.mutation.mutator import PromptMutator
from clastogen.stats.assertions import drop_upper_bound
from clastogen.stats.regression import compare_pass_counts
from clastogen.stats.sprt import estimate_p0
from clastogen.stats.types import SPRTConfig

logger = logging.getLogger(__name__)

_BASELINE_SKIPPED = "test skipped during baseline"
_BASELINE_UNSTABLE = "baseline: unstable"
_CANARY_PASSED = "canary: test passes with an empty prompt; read the prompt at call time, or assert on behavior that the prompt causes"


def config_from_baseline(
    outcomes: Sequence[bool], *, delta: float, max_steps: int, alpha: float = 0.05, beta: float = 0.10
) -> SPRTConfig | None:
    """Builds the SPRT config from baseline outcomes, or None when the raw pass rate is below MIN_BASELINE_RATE."""
    if len(outcomes) == 0 or sum(outcomes) / len(outcomes) < MIN_BASELINE_RATE:
        return None
    return SPRTConfig.from_absolute_drop(
        p0=estimate_p0(outcomes), delta=delta, alpha=alpha, beta=beta, max_steps=max_steps
    )


def measure_baseline(
    test_id: str, trial: Callable[[], bool], params: ClastogenParams
) -> tuple[BaselineRecord, SPRTConfig | None]:
    """Reruns the passing test to estimate p0; the config is None unless record.state is STABLE."""
    outcomes = [True]
    config = kind = None
    try:
        outcomes.extend(trial() for _ in range(BASELINE_RUNS - 1))
    except TrialSkipped:
        state, error = BaselineState.SKIPPED, _BASELINE_SKIPPED
    except TrialError as exc:
        state, error, kind = BaselineState.ERRORED, str(exc), exc.kind
    else:
        config = config_from_baseline(
            outcomes, delta=params.delta, max_steps=params.max_steps, alpha=params.alpha, beta=params.beta
        )
        state = BaselineState.UNSTABLE if config is None else BaselineState.STABLE
        error = None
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
        error_kind=kind,
    )
    return record, config


def _canary_passes(trial: Callable[[], bool], target: str) -> bool:
    """True when the test passes every run on an empty prompt; a crash or skip there proves nothing and is not a pass."""
    try:
        with inject_prompt(target, ""):
            try:
                return all(trial() for _ in range(CANARY_RUNS))
            except TrialSkipped:
                logger.debug("Canary skipped on empty prompt for target '%s'", target)
                return False
            except TrialError as exc:
                if exc.kind is ErrorKind.BUDGET:
                    logger.warning("Canary aborted for target '%s': %s", target, exc)
                else:
                    logger.debug("Canary errored on empty prompt for target '%s': %s", target, exc)
                return False
    except TrialError as exc:
        logger.warning("Canary skipped for target '%s' due to injection error: %s", target, exc)
        return False


def _apply_canary(
    trial: Callable[[], bool],
    params: ClastogenParams,
    evaluated: list[MutantExecution],
    budget: TrialBudget | None = None,
) -> list[MutantExecution]:
    """Turns the survivors of a test that killed nothing into ERROR when it also passes on an empty prompt.

    A kill already proves the test depends on the prompt, so the canary runs only without one.
    """
    unproven = (MutantStatus.SURVIVED, MutantStatus.INCONCLUSIVE)
    if any(e.status == MutantStatus.KILLED for e in evaluated) or not any(e.status in unproven for e in evaluated):
        return evaluated
    if budget is not None and not budget.fits(CANARY_RUNS):
        logger.warning("Canary skipped for target '%s': %s", params.target, BUDGET_EXHAUSTED)
        return evaluated
    if not _canary_passes(trial, params.target):
        return evaluated
    return [
        replace(e, status=MutantStatus.ERROR, error=_CANARY_PASSED, error_kind=ErrorKind.CANARY)
        if e.status in unproven
        else e
        for e in evaluated
    ]


def _count_passes(trial: Callable[[], bool], samples: int, mutant: Mutant | None = None) -> int | str:
    """Counts probe passes, or returns the reason why a skipped or failed trial invalidates the sample."""
    try:
        with inject_prompt(mutant.target_symbol, mutant.mutated_prompt) if mutant else nullcontext():
            return sum(trial() for _ in range(samples))
    except TrialSkipped:
        return "test skipped"
    except TrialError as exc:
        return str(exc)


def _label(baseline_passes: int, candidate_passes: int, samples: int, params: ClastogenParams) -> Behavior:
    """Classifies a mutant from probe counts: changed on a significant drop of at least delta, suspected when the bound cannot rule one out."""
    res = compare_pass_counts(baseline_passes, candidate_passes, samples, confidence=1 - params.alpha)
    threshold = params.delta - 1e-9
    if res.regressed and res.baseline_rate - res.candidate_rate >= threshold:
        return "changed"
    if drop_upper_bound(baseline_passes, candidate_passes, samples, params.alpha) >= threshold:
        return "suspected"
    return "no_change_found"


@dataclass(frozen=True, kw_only=True)
class ProbeRun:
    """What run_oracle found for one probe: each unsuppressed mutant is in exactly one label or gap."""

    labels: list[OracleRecord] = field(default_factory=list)
    gaps: list[ProbeGap] = field(default_factory=list)


def run_oracle(
    test_id: str,
    trial: Callable[[], bool],
    params: ClastogenParams,
    samples: int,
    prompt_text: str,
    state: ClastogenPluginState,
) -> ProbeRun:
    """Runs a probe on the original prompt and on every unsuppressed mutant; a mutant it cannot measure goes to a gap.

    Mutants another test already killed are labelled too, and every probe is judged alone at its own alpha, so adding
    a probe never lowers a label. A drop the test is too weak to call is suspected, not unchanged.
    """
    mutants = PromptMutator(params.target, state.custom_mutants).generate_mutants(prompt_text, params.max_mutants)
    mutants = [m for m in mutants if m.id not in state.suppressed_mutants]
    run = ProbeRun()

    def miss(missed: Sequence[Mutant], reason: str) -> ProbeRun:
        logger.warning("Probe '%s' did not measure %d mutant(s): %s", test_id, len(missed), reason)
        ids = tuple(m.id for m in missed)
        run.gaps.append(ProbeGap(test_id=test_id, target=params.target, mutant_ids=ids, reason=reason))
        return run

    if not mutants:
        return run
    if not state.budget.fits(2 * samples):
        return miss(mutants, BUDGET_EXHAUSTED)
    trial = state.budget.wrap(trial)
    baseline = _count_passes(trial, samples)
    if isinstance(baseline, str):
        return miss(mutants, f"original prompt: {baseline}")
    if baseline / samples < MIN_BASELINE_RATE:
        return miss(mutants, f"original prompt: flaky, {baseline}/{samples} passed")

    for i, mutant in enumerate(mutants):
        if not state.budget.fits(samples):
            return miss(mutants[i:], BUDGET_EXHAUSTED)
        candidate = _count_passes(trial, samples, mutant)
        if isinstance(candidate, str):
            miss([mutant], candidate)
        else:
            run.labels.append(OracleRecord(mutant.id, _label(baseline, candidate, samples, params)))
    return run
