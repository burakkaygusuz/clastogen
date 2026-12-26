from pathlib import Path

import pytest

from clastogen.core.models import CustomMutant
from clastogen.core.toml_tables import has_control_character, read_toml_tables

CUSTOM_MUTANTS_PATH = Path(".clastogen") / "mutants.toml"
_FIELDS = ("target", "original", "mutated", "description")


def load_custom_mutants(root_path: Path) -> tuple[CustomMutant, ...]:
    """Parses <rootdir>/.clastogen/mutants.toml; every entry needs string target, original, mutated and description."""
    candidate = root_path / CUSTOM_MUTANTS_PATH
    return tuple(_parse_entry(candidate, entry) for entry in read_toml_tables(candidate, "mutants", _FIELDS))


def _parse_entry(candidate: Path, entry: dict[str, object]) -> CustomMutant:
    for name in _FIELDS:
        if name not in entry:
            raise pytest.UsageError(f"Mutant entry in '{candidate}' missing '{name}': {entry}")
        if not isinstance(entry[name], str):
            raise pytest.UsageError(f"Mutant entry in '{candidate}': '{name}' must be a string: {entry}")
    for name in ("target", "original", "description"):
        if not str(entry[name]).strip():
            raise pytest.UsageError(f"Mutant entry in '{candidate}' has an empty '{name}': {entry}")
    for name in _FIELDS:
        if has_control_character(str(entry[name])):
            raise pytest.UsageError(
                f"Mutant entry in '{candidate}' has a control character in '{name}', "
                f"which would reach the terminal and the reports: {entry}"
            )
    return CustomMutant(**{name: str(entry[name]) for name in _FIELDS})
