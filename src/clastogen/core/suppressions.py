from pathlib import Path

import pytest

from clastogen.core.toml_tables import read_toml_tables, text_field

SUPPRESSIONS_PATH = Path(".clastogen") / "suppressions.toml"


def load_suppressions(root_path: Path) -> set[str]:
    """Parses suppressed mutant IDs from <rootdir>/.clastogen/suppressions.toml; every entry needs a reason."""
    path = root_path / SUPPRESSIONS_PATH
    parsed: set[str] = set()
    for entry in read_toml_tables(path, "suppressions", ("mutant_id", "reason")):
        mutant_id = text_field(path, entry, "mutant_id").strip()
        if not str(entry.get("reason") or "").strip():
            raise pytest.UsageError(
                f"Suppression for mutant '{mutant_id}' in '{path}' must specify a non-empty 'reason'."
            )
        parsed.add(mutant_id)
    return parsed
