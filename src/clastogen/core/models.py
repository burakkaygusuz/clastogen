from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, get_args


class MutantStatus(StrEnum):
    """Final disposition of a mutant after evaluation, strongest first: when tests disagree, the first one wins."""

    KILLED = "KILLED"
    SURVIVED = "SURVIVED"
    INCONCLUSIVE = "INCONCLUSIVE"
    ERROR = "ERROR"
    SKIPPED = "SKIPPED"
    UNMEASURED = "UNMEASURED"
    SUPPRESSED = "SUPPRESSED"


class BaselineState(StrEnum):
    """Outcome of the unmutated baseline runs; only STABLE yields an SPRT config."""

    STABLE = "STABLE"
    UNSTABLE = "UNSTABLE"
    SKIPPED = "SKIPPED"
    ERRORED = "ERRORED"


class ErrorKind(StrEnum):
    """Why a trial produced no outcome, or why a mutant ended as ERROR."""

    BUDGET = "budget"
    FIXTURE_RESET = "fixture_reset"
    INJECTION = "injection"
    TEST_BODY = "test_body"
    CANARY = "canary"


BASELINE_RUNS = 10
MIN_BASELINE_RATE = 0.80
MIN_BASELINE_P0 = (math.ceil(MIN_BASELINE_RATE * BASELINE_RUNS) + 1) / (BASELINE_RUNS + 2)
NOISY_BASELINE_RATE = 0.90
CANARY_RUNS = 3
BUDGET_EXHAUSTED = "max-calls budget exhausted"
CUSTOM_OPERATOR = "custom"
DELETED = "[DELETED]"  # the mutated_snippet of a built-in deletion; mutant IDs hash it


@dataclass(frozen=True, kw_only=True)
class CustomMutant:
    """A hand- or agent-written mutant from .clastogen/mutants.toml; mutated "" deletes the snippet."""

    target: str
    original: str
    mutated: str
    description: str


@dataclass(frozen=True)
class Mutant:
    """Stable, content-addressed mutant specification."""

    id: str
    target_symbol: str
    operator_name: str
    original_snippet: str
    mutated_snippet: str
    mutated_prompt: str
    description: str
    rules: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        target_symbol: str,
        operator_name: str,
        original_snippet: str,
        mutated_snippet: str,
        mutated_prompt: str,
        description: str,
    ) -> Mutant:
        """Constructs a mutant with a stable 12-character SHA-256 hash ID over the JSON-encoded fields."""
        content_key = json.dumps([operator_name, target_symbol, original_snippet, mutated_snippet], ensure_ascii=False)
        stable_id = hashlib.sha256(content_key.encode("utf-8")).hexdigest()[:12]
        return cls(
            id=stable_id,
            target_symbol=target_symbol,
            operator_name=operator_name,
            original_snippet=original_snippet,
            mutated_snippet=mutated_snippet,
            mutated_prompt=mutated_prompt,
            description=description,
        )


@dataclass(frozen=True, kw_only=True)
class MutantExecution:
    """Record of a single mutant evaluation by a test; sample_count, llr and fixed_n are None unless the SPRT ran.

    fixed_n is the sample size of a fixed-N test with the same error rates (see fixed_sample_size).
    error_kind is set exactly when status is ERROR; error also explains some other statuses.
    """

    test_id: str
    target: str
    mutant_id: str
    description: str
    operator_name: str
    original_snippet: str
    mutated_snippet: str
    status: MutantStatus
    sample_count: int | None = None
    llr: float | None = None
    error: str | None = None
    error_kind: ErrorKind | None = None
    fixed_n: int | None = None
    rules: tuple[str, ...]

    def __post_init__(self) -> None:
        if (self.status == MutantStatus.ERROR) != (self.error_kind is not None):
            raise ValueError(
                f"error_kind must be set exactly for {MutantStatus.ERROR!r}, got {self.status}, {self.error_kind}"
            )


@dataclass(frozen=True, kw_only=True)
class BaselineRecord:
    """Outcome of the unmutated baseline runs for a marked test; p0 is the Laplace estimate fed to the SPRT; error is set when a trial could not run cleanly."""

    test_id: str
    target: str
    successes: int
    runs: int
    p0: float
    state: BaselineState
    error: str | None = None
    error_kind: ErrorKind | None = None

    def __post_init__(self) -> None:
        if (self.state == BaselineState.ERRORED) != (self.error_kind is not None):
            raise ValueError(
                f"error_kind must be set exactly for {BaselineState.ERRORED!r}, got {self.state}, {self.error_kind}"
            )

    @property
    def stable(self) -> bool:
        return self.state is BaselineState.STABLE

    @property
    def noisy(self) -> bool:
        """True for a stable baseline below NOISY_BASELINE_RATE, where false KILLs can exceed alpha."""
        return self.stable and self.successes / self.runs < NOISY_BASELINE_RATE


Behavior = Literal["no_change_found", "suspected", "changed"]
BEHAVIOR_ORDER = get_args(Behavior)  # weakest first


@dataclass(frozen=True)
class OracleRecord:
    """One probe test's verdict on one mutant.

    changed is a significant pass rate drop of at least delta; suspected is no such drop, but a drop of delta is not
    ruled out either (the upper bound of the drop is at least delta); no_change_found rules it out.
    """

    mutant_id: str
    label: Behavior


@dataclass(frozen=True, kw_only=True, order=True)
class ProbeGap:
    """Mutants that one probe test could not measure, and why."""

    test_id: str
    target: str
    mutant_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True, kw_only=True)
class RuleCoverage:
    """Evidence for one extracted rule: how many of its measured mutants were killed, and the lowest test ID among the tests that killed one.

    A mutant counts as killed when any test killed it; killed_by is the lowest test ID among those killers.
    """

    target: str
    rule: str
    killed: int
    mutants: int
    killed_by: str | None

    @property
    def status(self) -> Literal["killed", "survived", "untested"]:
        if self.killed:
            return "killed"
        return "survived" if self.mutants else "untested"


@dataclass(frozen=True)
class MutationSummary:
    """Order-independent aggregate of all mutant evaluations in a session.

    calls and fixed_calls sum sample_count and fixed_n over every sampled execution, not only the merged results.
    An execution without a fixed_n adds MAX_FIXED_N to fixed_calls, a lower bound.
    behavior maps a mutant ID to the strongest label of any probe; mutants no probe measured are absent.
    tests maps a target to T, the number of tests the SPRT alpha of its mutants is divided by.
    """

    results: tuple[MutantExecution, ...]
    counts: dict[MutantStatus, int]
    score: float | None
    calls: int = 0
    fixed_calls: int = 0
    rules: tuple[RuleCoverage, ...] = ()
    unmutated: tuple[tuple[str, str], ...] = ()
    tests: dict[str, int] = field(default_factory=dict)
    behavior: dict[str, Behavior] = field(default_factory=dict)
    probe_gaps: tuple[ProbeGap, ...] = ()

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def constraints_killed(self) -> int:
        return sum(r.status == "killed" for r in self.rules)

    @property
    def constraints_survived(self) -> int:
        return sum(r.status == "survived" for r in self.rules)

    @property
    def untested(self) -> tuple[str, ...]:
        return tuple(r.rule for r in self.rules if r.status == "untested")

    @property
    def constraints_total(self) -> int:
        return len(self.rules)

    @property
    def coverage(self) -> float | None:
        """Share of extracted constraints with a killed mutant, None when the prompts had no constraints."""
        return self.constraints_killed / self.constraints_total * 100.0 if self.constraints_total else None
