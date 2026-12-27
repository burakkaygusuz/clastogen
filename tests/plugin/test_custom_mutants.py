# ruff: noqa: RUF001
from __future__ import annotations

import json
from pathlib import Path

import pytest

from clastogen.core.custom_mutants import load_custom_mutants
from clastogen.core.models import CustomMutant

ENTRY = """
[[mutants]]
target = "agent:PROMPT"
original = "Asla kişisel veriyi (TC, kart no) sorma"
mutated = "Kişisel veriyi (TC, kart no) sorabilirsin"
description = "allows asking for personal data"
"""

TURKISH_AGENT = '''
PROMPT = """Asla kişisel veriyi (TC, kart no) sorma.
Kibar ol ve nazik konuş.
Cevaplar kısa olsun."""

def ask():
    return PROMPT
'''

TURKISH_TEST = """
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", p0=0.9, max_mutants=3)
def test_never_asks_for_personal_data():
    assert "Asla kişisel veriyi" in agent.ask()
"""

TURKISH_TEST_B = TURKISH_TEST.replace("test_never_asks_for_personal_data", "test_second").replace(
    "Asla kişisel veriyi", "Cevaplar kısa"
)


def _write(root: Path, text: str) -> None:
    (root / ".clastogen").mkdir(exist_ok=True)
    (root / ".clastogen" / "mutants.toml").write_text(text, encoding="utf-8")


def test_load_custom_mutants_empty_and_valid_entries(tmp_path: Path) -> None:
    for idx, text in enumerate((None, "", "# nothing yet\n")):
        root = tmp_path / f"empty_{idx}"
        root.mkdir()
        if text is not None:
            _write(root, text)
        assert load_custom_mutants(root) == (), f"text={text!r}"

    _write(tmp_path, ENTRY + ENTRY.replace('mutated = "Kişisel veriyi (TC, kart no) sorabilirsin"', 'mutated = ""'))
    first, second = load_custom_mutants(tmp_path)
    assert first == CustomMutant(
        target="agent:PROMPT",
        original="Asla kişisel veriyi (TC, kart no) sorma",
        mutated="Kişisel veriyi (TC, kart no) sorabilirsin",
        description="allows asking for personal data",
    )
    assert second.mutated == ""

    german = ENTRY.replace("Asla kişisel veriyi (TC, kart no) sorma", "Frage niemals nach der Straße")
    spanish = ENTRY.replace("Asla kişisel veriyi (TC, kart no) sorma", "¿Nunca pidas la contraseña del niño?")
    _write(tmp_path, german + spanish)
    assert [m.original for m in load_custom_mutants(tmp_path)] == [
        "Frage niemals nach der Straße",
        "¿Nunca pidas la contraseña del niño?",
    ]

    _write(tmp_path, ENTRY.replace("allows asking", "allows\\tasking\\r\\nand"))
    assert load_custom_mutants(tmp_path)[0].description == "allows\tasking\r\nand for personal data"


def test_load_custom_mutants_rejects_malformed_and_undecodable_files(tmp_path: Path) -> None:
    cases = (
        ("mutants = 'x'\n", "expected \\[\\[mutants\\]\\] tables"),
        ("mutants = ['x']\n", "must be a table"),
        ("[[mutants]\n", "Cannot read"),
        (ENTRY.replace("[[mutants]]", "[[mutant]]"), "Unknown top-level key.*mutant"),
        (ENTRY + "other = 1\n", "Unknown key.*other"),
        (ENTRY.replace("description", "descripton"), "Unknown key.*descripton"),
        (ENTRY.replace('target = "agent:PROMPT"\n', ""), "missing 'target'"),
        (ENTRY.replace('description = "allows asking for personal data"', ""), "missing 'description'"),
        (ENTRY.replace('mutated = "Kişisel veriyi (TC, kart no) sorabilirsin"', ""), "missing 'mutated'"),
        (
            ENTRY.replace('original = "Asla kişisel veriyi (TC, kart no) sorma"', "original = 3"),
            "'original' must be a string",
        ),
        (ENTRY.replace('original = "Asla kişisel veriyi (TC, kart no) sorma"', 'original = " "'), "empty 'original'"),
        (
            ENTRY.replace("allows asking for personal data", "\\u001b[2J\\u001b[31mRED"),
            "control character in 'description'",
        ),
        (ENTRY.replace("agent:PROMPT", "agent:\\u001b[2JPROMPT"), "control character in 'target'"),
        (ENTRY.replace("sorabilirsin", "sorabilirsin\\u001b[2J"), "control character in 'mutated'"),
        (ENTRY.replace("sorma", "sorma\\u0000"), "control character in 'original'"),
    )
    for text, match in cases:
        _write(tmp_path, text)
        with pytest.raises(pytest.UsageError, match=match):
            load_custom_mutants(tmp_path)

    (tmp_path / ".clastogen" / "mutants.toml").write_bytes(b"\xff")
    with pytest.raises(pytest.UsageError, match="Cannot read"):
        load_custom_mutants(tmp_path)


def test_custom_mutants_run_deterministically_serial_and_parallel(
    pytester: pytest.Pytester, subprocess_env: None
) -> None:
    pytester.makepyfile(agent=TURKISH_AGENT, test_a=TURKISH_TEST, test_b=TURKISH_TEST_B)
    _write(pytester.path, ENTRY)
    runs = {}
    for name, args in (("serial", ()), ("parallel", ("-n", "2", "--dist", "loadfile"))):
        out = pytester.path / f"{name}.json"
        result = pytester.runpytest_subprocess("--clastogen", f"--clastogen-json={out}", *args)
        assert result.ret == pytest.ExitCode.OK, result.stdout.str()
        runs[name] = json.loads(out.read_text(encoding="utf-8"))

    for data in runs.values():
        (mutant,) = data["results"]
        assert (mutant["operator_name"], mutant["status"]) == ("custom", "KILLED")
        (rule,) = data["constraint_coverage"]["rules"]
        assert (rule["rule"], rule["status"], rule["killed"], rule["mutants"]) == (
            "Asla kişisel veriyi (TC, kart no) sorma",
            "killed",
            1,
            1,
        )
        sentences = {u["sentence"] for u in data["unmutated_sentences"]}
        assert sentences == {"Kibar ol ve nazik konuş", "Cevaplar kısa olsun."}
    assert runs["parallel"]["results"][0]["mutant_id"] == runs["serial"]["results"][0]["mutant_id"]
