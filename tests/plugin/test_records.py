"""Records keep their types on the way from an xdist worker to the reports."""

from clastogen.core.models import (
    BaselineRecord,
    BaselineState,
    ErrorKind,
    MutantExecution,
    MutantStatus,
    ProbeGap,
)
from clastogen.pytest_plugin.records import Records


def test_payload_restores_record_types() -> None:
    execution = MutantExecution(
        test_id="t",
        target="a:P",
        mutant_id="m",
        description="d",
        operator_name="op",
        original_snippet="a",
        mutated_snippet="b",
        status=MutantStatus.ERROR,
        error_kind=ErrorKind.TEST_BODY,
        rules=("r",),
    )
    baseline = BaselineRecord(
        test_id="t",
        target="a:P",
        successes=1,
        runs=2,
        p0=0.5,
        state=BaselineState.ERRORED,
        error_kind=ErrorKind.INJECTION,
    )
    gap = ProbeGap(test_id="t", target="a:P", mutant_ids=("m",), reason="why")
    sent = Records(executions=[execution], baselines=[baseline], probe_gaps=[gap])
    received = Records.from_payload(sent.to_payload())
    assert received == sent
    assert received.executions[0].error_kind is ErrorKind.TEST_BODY
    assert received.baselines[0].error_kind is ErrorKind.INJECTION
