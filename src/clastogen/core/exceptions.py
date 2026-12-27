"""Raised inside a mutation trial and translated by the plugin into SKIPPED or ERROR statuses."""

from clastogen.core.models import ErrorKind


class TrialSkipped(Exception):
    """The test called pytest.skip during a trial."""


class TrialError(Exception):
    """A trial could not produce a pass/fail outcome; the message is the recorded reason."""

    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind
