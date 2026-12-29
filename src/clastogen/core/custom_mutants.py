from dataclasses import fields
from pathlib import Path

from clastogen.core.models import CustomMutant
from clastogen.core.toml_tables import read_toml_tables, text_field

CUSTOM_MUTANTS_PATH = Path(".clastogen") / "mutants.toml"
_FIELDS = tuple(f.name for f in fields(CustomMutant))


def load_custom_mutants(root_path: Path) -> tuple[CustomMutant, ...]:
    """Parses <rootdir>/.clastogen/mutants.toml; every field is a required string, and only mutated may be empty."""
    path = root_path / CUSTOM_MUTANTS_PATH
    return tuple(
        CustomMutant(**{name: text_field(path, entry, name, may_be_empty=name == "mutated") for name in _FIELDS})
        for entry in read_toml_tables(path, "mutants", _FIELDS)
    )
