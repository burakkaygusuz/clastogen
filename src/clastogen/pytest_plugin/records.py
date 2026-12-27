from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, TypedDict, cast

import pytest

from clastogen.core.config import ClastogenPluginState
from clastogen.core.models import (
    BaselineRecord,
    BaselineState,
    Behavior,
    MutantExecution,
    MutantStatus,
    OracleRecord,
)

_RECORDS_KEY = "clastogen_records"


class BaselinePayload(TypedDict):
    test_id: str
    target: str
    successes: int
    runs: int
    p0: float
    state: str
    error: str | None


class ExecutionPayload(TypedDict):
    test_id: str
    target: str
    mutant_id: str
    description: str
    operator_name: str
    original_snippet: str
    mutated_snippet: str
    status: str
    sample_count: int | None
    llr: float | None
    error: str | None
    fixed_n: int | None
    rules: list[str]


class OraclePayload(TypedDict):
    mutant_id: str
    label: Behavior


class RecordsPayload(TypedDict):
    """Records of one marked test; execnet serializes only exact builtin types, so statuses travel as plain str."""

    baselines: list[BaselinePayload]
    executions: list[ExecutionPayload]
    constraints: list[list[str]]
    unmutated: list[list[str]]
    oracle: list[OraclePayload]
    tests: dict[str, int]
    targets: list[str]


def to_payload(
    baselines: Sequence[BaselineRecord] = (),
    executions: Sequence[MutantExecution] = (),
    constraints: Sequence[list[str]] = (),
    unmutated: Sequence[list[str]] = (),
    oracle: Sequence[OracleRecord] = (),
    tests: dict[str, int] | None = None,
    targets: Sequence[str] = (),
) -> RecordsPayload:
    """Serializes records of one marked test into builtin types for execnet transport."""
    return {
        "baselines": [
            {
                "test_id": b.test_id,
                "target": b.target,
                "successes": b.successes,
                "runs": b.runs,
                "p0": b.p0,
                "state": str(b.state),
                "error": b.error,
            }
            for b in baselines
        ],
        "executions": [
            {
                "test_id": r.test_id,
                "target": r.target,
                "mutant_id": r.mutant_id,
                "description": r.description,
                "operator_name": r.operator_name,
                "original_snippet": r.original_snippet,
                "mutated_snippet": r.mutated_snippet,
                "status": str(r.status),
                "sample_count": r.sample_count,
                "llr": r.llr,
                "error": r.error,
                "fixed_n": r.fixed_n,
                "rules": list(r.rules),
            }
            for r in executions
        ],
        "constraints": list(constraints),
        "unmutated": list(unmutated),
        "oracle": [{"mutant_id": o.mutant_id, "label": o.label} for o in oracle],
        "tests": tests or {},
        "targets": list(targets),
    }


class _DecodedRecords(NamedTuple):
    baselines: list[BaselineRecord]
    oracle: list[OracleRecord]
    executions: list[MutantExecution]
    constraints: set[tuple[str, str]]
    unmutated: set[tuple[str, str]]
    tests: dict[str, int]
    targets: set[str]


def _decode_records(payload: RecordsPayload) -> _DecodedRecords:
    """Validates and decodes a serialized RecordsPayload without mutating plugin state."""
    baselines = [
        BaselineRecord(
            test_id=b["test_id"],
            target=b["target"],
            successes=b["successes"],
            runs=b["runs"],
            p0=b["p0"],
            state=BaselineState(b["state"]),
            error=b["error"],
        )
        for b in payload["baselines"]
    ]
    oracle = [OracleRecord(mutant_id=o["mutant_id"], label=o["label"]) for o in payload["oracle"]]
    executions = [
        MutantExecution(
            test_id=r["test_id"],
            target=r["target"],
            mutant_id=r["mutant_id"],
            description=r["description"],
            operator_name=r["operator_name"],
            original_snippet=r["original_snippet"],
            mutated_snippet=r["mutated_snippet"],
            status=MutantStatus(r["status"]),
            sample_count=r["sample_count"],
            llr=r["llr"],
            error=r["error"],
            fixed_n=r["fixed_n"],
            rules=tuple(r["rules"]),
        )
        for r in payload["executions"]
    ]
    return _DecodedRecords(
        baselines=baselines,
        oracle=oracle,
        executions=executions,
        constraints={(target, rule) for target, rule in payload["constraints"]},
        unmutated={(target, sentence) for target, sentence in payload["unmutated"]},
        tests=dict(payload["tests"]),
        targets=set(payload["targets"]),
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
            decoded = _decode_records(cast("RecordsPayload", payload))
            self._state.marked_tests_count += 1
            self._state.constraints.update(decoded.constraints)
            self._state.unmutated.update(decoded.unmutated)
            self._state.tests.update(decoded.tests)
            self._state.measured_targets.update(decoded.targets)
            self._state.baselines.extend(decoded.baselines)
            self._state.oracle.extend(decoded.oracle)
            self._state.executions.extend(decoded.executions)
