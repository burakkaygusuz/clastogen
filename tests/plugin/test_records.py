"""Records keep their values and types on the way from an xdist worker to the reports."""

from dataclasses import replace

import pytest

from clastogen.core.models import (
    BaselineRecord,
    BaselineState,
    ErrorKind,
    MutantExecution,
    MutantStatus,
    OracleRecord,
    ProbeGap,
)
from clastogen.core.records import Records

EXECUTION = MutantExecution(
    test_id="t",
    target="a:P",
    mutant_id="m",
    description="d",
    operator_name="op",
    original_snippet="a",
    mutated_snippet="b",
    status=MutantStatus.ERROR,
    sample_count=3,
    llr=0.5,
    error="why",
    error_kind=ErrorKind.TEST_BODY,
    fixed_n=18,
    rules=("r",),
)
BASELINE = BaselineRecord(
    test_id="t",
    target="a:P",
    successes=1,
    runs=2,
    p0=0.5,
    state=BaselineState.ERRORED,
    error="why",
    error_kind=ErrorKind.INJECTION,
)
SENT = Records(
    baselines=[BASELINE],
    executions=[EXECUTION],
    constraints=[("a:P", "r")],
    unmutated=[("a:P", "s")],
    oracle=[OracleRecord("m", "changed")],
    probe_gaps=[ProbeGap(test_id="t", target="a:P", mutant_ids=("m",), reason="why")],
    tests={"a:P": 2},
    targets=["a:P"],
)


def test_payload_and_merge_keep_every_value_and_type() -> None:
    received = Records.from_payload(SENT.to_payload())
    assert repr(received) == repr(SENT)  # == treats a StrEnum and its plain string as equal
    collected = Records()
    collected.merge(received)
    assert repr(collected) == repr(SENT)


def test_an_error_has_a_kind_and_nothing_else_does() -> None:
    for change in ({"error_kind": None}, {"status": MutantStatus.SKIPPED}):
        with pytest.raises(ValueError, match="error_kind must be set exactly"):
            replace(EXECUTION, **change)
    for change in ({"error_kind": None}, {"state": BaselineState.SKIPPED}):
        with pytest.raises(ValueError, match="error_kind must be set exactly"):
            replace(BASELINE, **change)
