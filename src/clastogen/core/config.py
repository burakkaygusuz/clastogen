from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from clastogen.core.exceptions import TrialError
from clastogen.core.models import (
    BUDGET_EXHAUSTED,
    MIN_BASELINE_P0,
    BaselineRecord,
    CustomMutant,
    ErrorKind,
    MutantExecution,
    MutationSummary,
    OracleRecord,
    ProbeGap,
)
from clastogen.stats.regression import fisher_min_p_value
from clastogen.stats.types import check_error_rates, check_int, check_unit


@dataclass(frozen=True, kw_only=True)
class RunPlan:
    """Worst-case work of one marked test, computed at collection; rules are empty for a probe, which records none."""

    test_id: str
    target: str
    rules: tuple[str, ...]
    mutants: int
    suppressed: int
    calls: int


class TrialBudget:
    """Counts the trials one process runs against --clastogen-max-calls; limit None means no cap.

    The runner checks that a whole sample set fits before starting it. Each attempted trial spends one call.
    """

    def __init__(self, limit: int | None = None) -> None:
        if limit is not None:
            check_int("limit", limit, 0)
        self._remaining = limit

    @property
    def remaining(self) -> int | None:
        return self._remaining

    def fits(self, units: int) -> bool:
        return self._remaining is None or self._remaining >= units

    def wrap(self, trial: Callable[[], bool]) -> Callable[[], bool]:
        def counted() -> bool:
            if self._remaining is not None:
                if self._remaining <= 0:
                    raise TrialError(ErrorKind.BUDGET, BUDGET_EXHAUSTED)
                self._remaining -= 1
            return trial()

        return counted


@dataclass
class ClastogenPluginState:
    """Type-safe state stored in pytest config.stash."""

    executions: list[MutantExecution] = field(default_factory=list)
    baselines: list[BaselineRecord] = field(default_factory=list)
    oracle: list[OracleRecord] = field(default_factory=list)
    probe_gaps: list[ProbeGap] = field(default_factory=list)
    summary: MutationSummary | None = None
    constraints: set[tuple[str, str]] = field(default_factory=set)
    unmutated: set[tuple[str, str]] = field(default_factory=set)
    tests: dict[str, int] = field(default_factory=dict)
    killed_mutants: set[str] = field(default_factory=set)
    suppressed_mutants: set[str] = field(default_factory=set)
    custom_mutants: tuple[CustomMutant, ...] = ()
    measured_targets: set[str] = field(default_factory=set)
    marked_tests_count: int = 0
    preview: list[RunPlan] = field(default_factory=list)
    budget: TrialBudget = field(default_factory=TrialBudget)


@dataclass(frozen=True)
class ClastogenParams:
    """Arguments of @pytest.mark.clastogen; p0=None measures the baseline instead of assuming it.

    oracle_samples makes the test a probe: with --clastogen-oracle it runs that many times on the original prompt and
    on every mutant to find the mutants that change behavior (delta is the minimum drop, alpha the significance and
    the one-sided confidence of the bound that rules a drop out), and it gets no SPRT verdict of its own.
    """

    target: str
    max_mutants: int = 5
    delta: float = 0.30
    p0: float | None = None
    max_steps: int = 20
    alpha: float = 0.05
    beta: float = 0.10
    oracle_samples: int | None = None

    def __post_init__(self) -> None:
        for name, value in (("max_mutants", self.max_mutants), ("max_steps", self.max_steps)):
            check_int(name, value, 1)
        if self.oracle_samples is not None:
            check_int("oracle_samples", self.oracle_samples, 5)
        for name, value in (("delta", self.delta), ("alpha", self.alpha), ("beta", self.beta)):
            check_unit(name, value)
        if self.p0 is not None:
            check_unit("p0", self.p0)
        if self.oracle_samples is not None and self.alpha >= 0.5:
            raise ValueError(f"alpha must be < 0.5 for a probe, got {self.alpha}")
        if self.oracle_samples is not None and fisher_min_p_value(self.oracle_samples) >= self.alpha:
            raise ValueError(
                f"oracle_samples={self.oracle_samples} is too few for alpha={self.alpha}: no drop can be significant"
            )
        if self.p0 is not None and self.delta >= self.p0:
            raise ValueError(f"delta must be < p0, got delta={self.delta}, p0={self.p0}")
        if self.p0 is None and self.oracle_samples is None and self.delta >= MIN_BASELINE_P0:
            raise ValueError(
                f"delta must be < {MIN_BASELINE_P0:.2f}, the lowest p0 an accepted baseline can measure, got delta={self.delta}"
            )
        check_error_rates(self.alpha, self.beta)
