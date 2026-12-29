"""Everything one marked test found, in a form that an xdist worker can send to the controller."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from itertools import repeat
from typing import Any, get_args, get_origin, get_type_hints

from clastogen.core.models import BaselineRecord, MutantExecution, OracleRecord, ProbeGap


def _restore(record: type, payload: dict[str, Any]) -> dict[str, Any]:
    """Decodes each field of a dataclass."""
    hints = get_type_hints(record)
    return {name: _decode(hints[name], value) for name, value in payload.items()}


def _decode(kind: object, value: object) -> object:
    """Restores a value of the annotated type kind from its JSON form."""
    args = get_args(kind)
    if isinstance(value, dict):
        if isinstance(kind, type) and is_dataclass(kind):
            return kind(**_restore(kind, value))
        return {key: _decode(args[1], v) for key, v in value.items()}
    if isinstance(value, list):
        if get_origin(kind) is tuple:
            return tuple(map(_decode, repeat(args[0]) if args[-1] is ... else args, value))
        return [_decode(args[0], v) for v in value]
    enum = next((k for k in (kind, *args) if isinstance(k, type) and issubclass(k, Enum)), None)
    return value if enum is None or value is None else enum(value)


@dataclass(frozen=True, kw_only=True)
class Records:
    """The payload, its decoding and the merge all follow the field annotations, so a new field needs no other change.

    constraints are the (target, rule) pairs of the prompt whether or not a mutant was made for them; unmutated are the
    (target, sentence) pairs that rule discovery skipped.
    """

    baselines: list[BaselineRecord] = field(default_factory=list)
    executions: list[MutantExecution] = field(default_factory=list)
    constraints: list[tuple[str, str]] = field(default_factory=list)
    unmutated: list[tuple[str, str]] = field(default_factory=list)
    oracle: list[OracleRecord] = field(default_factory=list)
    probe_gaps: list[ProbeGap] = field(default_factory=list)
    tests: dict[str, int] = field(default_factory=dict)
    targets: list[str] = field(default_factory=list)

    def merge(self, other: Records) -> None:
        """Adds what another test found; every field is a list or a dict."""
        for f in fields(self):
            mine, theirs = getattr(self, f.name), getattr(other, f.name)
            if isinstance(mine, dict):
                mine.update(theirs)
            else:
                mine.extend(theirs)

    def to_payload(self) -> dict[str, Any]:
        """Goes through JSON because execnet serializes only exact builtin types, not a StrEnum."""
        payload: dict[str, Any] = json.loads(json.dumps(asdict(self)))
        return payload

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Records:
        return cls(**_restore(cls, payload))
