"""A fake pytest terminal reporter that records the lines of the Clastogen summary."""

from __future__ import annotations

from collections.abc import Sequence

from clastogen.core.config import ClastogenPluginState
from clastogen.core.models import OracleRecord
from clastogen.reporting import terminal
from clastogen.reporting.scoring import summarize


class _Config:
    def __init__(self, verbosity: int = 0, **options: bool | float | None) -> None:
        self._verbosity = verbosity
        self._options = options

    def getoption(self, name: str, default: bool | float | None = None) -> bool | float | None:
        return self._options.get(name, default)

    def get_verbosity(self) -> int:
        return self._verbosity


class Reporter:
    def __init__(self, verbosity: int = 0, **options: bool | float | None) -> None:
        self.config = _Config(verbosity=verbosity, **options)
        self.lines: list[str] = []
        self.marked: list[tuple[str, dict[str, bool]]] = []

    def write_line(self, line: str, **markup: bool) -> None:
        self.lines.append(line)
        self.marked.append((line, markup))

    def write_sep(self, sep: str, title: str = "", **_: bool) -> None:
        self.lines.append(f"{sep} {title}".strip())


def write(
    state: ClastogenPluginState,
    *,
    verbosity: int = 0,
    constraints: Sequence[tuple[str, str]] = (),
    oracle: Sequence[OracleRecord] = (),
    unmutated: Sequence[tuple[str, str]] = (),
    **options: bool | float | None,
) -> list[str]:
    reporter = Reporter(verbosity=verbosity, **options)
    summary = summarize(state.records.executions, constraints, oracle, unmutated, tests=state.records.tests)
    terminal.write(reporter, state, summary)
    return reporter.lines
