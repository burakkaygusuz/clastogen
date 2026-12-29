"""Collects the records of marked tests in the process that reports them, in-process or from an xdist worker."""

from __future__ import annotations

from typing import Any

import pytest

from clastogen.core.config import ClastogenPluginState
from clastogen.core.records import Records

_RECORDS_KEY = "clastogen_records"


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
        properties: list[tuple[str, Any]] = report.user_properties
        for key, payload in properties:
            if key != _RECORDS_KEY:
                continue
            decoded = Records.from_payload(payload)
            self._state.marked_tests_count += 1
            self._state.records.merge(decoded)
