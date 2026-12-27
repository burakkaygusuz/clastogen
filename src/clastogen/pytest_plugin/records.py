"""Carries the records of one marked test to the process that reports them, in-process or from an xdist worker."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any, cast

import pytest

from clastogen.core.config import ClastogenPluginState
from clastogen.core.models import (
    BaselineRecord,
    BaselineState,
    ErrorKind,
    MutantExecution,
    MutantStatus,
    OracleRecord,
    ProbeGap,
)

_RECORDS_KEY = "clastogen_records"


def _error_kind(value: str | None) -> ErrorKind | None:
    return None if value is None else ErrorKind(value)


@dataclass(frozen=True, kw_only=True)
class Records:
    """Everything one marked test found. The payload is derived from the fields, so a new field needs no other change
    unless its type has no JSON equivalent; from_payload restores those types."""

    baselines: list[BaselineRecord] = field(default_factory=list)
    executions: list[MutantExecution] = field(default_factory=list)
    constraints: list[tuple[str, str]] = field(default_factory=list)
    unmutated: list[tuple[str, str]] = field(default_factory=list)
    oracle: list[OracleRecord] = field(default_factory=list)
    probe_gaps: list[ProbeGap] = field(default_factory=list)
    tests: dict[str, int] = field(default_factory=dict)
    targets: list[str] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        """Goes through JSON because execnet serializes only exact builtin types, not a StrEnum."""
        payload: dict[str, Any] = json.loads(json.dumps(asdict(self)))
        return payload

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Records:
        baselines = [BaselineRecord(**b) for b in payload["baselines"]]
        executions = [MutantExecution(**e) for e in payload["executions"]]
        gaps = [ProbeGap(**g) for g in payload["probe_gaps"]]
        return replace(
            cls(**payload),
            baselines=[
                replace(b, state=BaselineState(b.state), error_kind=_error_kind(b.error_kind)) for b in baselines
            ],
            executions=[
                replace(e, status=MutantStatus(e.status), error_kind=_error_kind(e.error_kind), rules=tuple(e.rules))
                for e in executions
            ],
            constraints=[(target, rule) for target, rule in payload["constraints"]],
            unmutated=[(target, sentence) for target, sentence in payload["unmutated"]],
            oracle=[OracleRecord(**o) for o in payload["oracle"]],
            probe_gaps=[replace(g, mutant_ids=tuple(g.mutant_ids)) for g in gaps],
        )


class _RecordCollector:
    """Ingests records attached to marked-test reports (in-process or xdist).

    Lifecycle: open while ``state.summary is None``, sealed once ``pytest_sessionfinish``
    computes ``state.summary``. Late reports after sealing are ignored, and each payload is
    fully decoded before mutating state so malformed worker payloads leave state untouched.
    """

    def __init__(self, state: ClastogenPluginState) -> None:
        self._state = state

    @property
    def sealed(self) -> bool:
        return self._state.summary is not None

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when != "call" or self.sealed:
            return
        for key, payload in report.user_properties:
            if key != _RECORDS_KEY:
                continue
            decoded = Records.from_payload(cast("dict[str, Any]", payload))
            self._state.marked_tests_count += 1
            self._state.constraints.update(decoded.constraints)
            self._state.unmutated.update(decoded.unmutated)
            self._state.tests.update(decoded.tests)
            self._state.measured_targets.update(decoded.targets)
            self._state.baselines.extend(decoded.baselines)
            self._state.oracle.extend(decoded.oracle)
            self._state.probe_gaps.extend(decoded.probe_gaps)
            self._state.executions.extend(decoded.executions)
