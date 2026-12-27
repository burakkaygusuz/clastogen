# ruff: noqa: RUF001
from __future__ import annotations

import json
from pathlib import Path

import pytest

from clastogen.core.config import ClastogenParams
from clastogen.core.custom_mutants import load_custom_mutants
from clastogen.core.models import CANARY_RUNS, CustomMutant
from clastogen.execution.runner import plan_test
from clastogen.mutation.mutator import PromptMutator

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


def test_stale_entry_fails_serial_and_xdist(pytester: pytest.Pytester, subprocess_env: None) -> None:
    pytester.makepyfile(agent=TURKISH_AGENT, test_a=TURKISH_TEST, test_b=TURKISH_TEST_B)
    _write(pytester.path, ENTRY.replace("Asla kişisel", "Hep kişisel"))

    serial = pytester.runpytest("--clastogen", "test_a.py")
    assert serial.ret == pytest.ExitCode.USAGE_ERROR
    assert "Hep kişisel veriyi" in serial.stderr.str()
    assert "NFC" in serial.stderr.str()
    assert "must occur exactly once" in serial.stderr.str()

    parallel = pytester.runpytest_subprocess("--clastogen", "-n", "2", "--dist", "loadfile")
    out = parallel.stdout.str()
    assert parallel.ret == pytest.ExitCode.TESTS_FAILED, out
    assert "2 failed" in out
    assert "must occur exactly once" in out
    assert "INTERNALERROR" not in out


def test_unmeasured_target_warning_conditions(pytester: pytest.Pytester) -> None:
    probe = TURKISH_TEST.replace("p0=0.9, max_mutants=3", "max_mutants=3, oracle_samples=20")
    pytester.makepyfile(
        agent=TURKISH_AGENT,
        test_a=TURKISH_TEST,
        test_plain="def test_ok():\n    pass\n",
        test_p=probe,
    )
    _write(pytester.path, ENTRY + ENTRY.replace("agent:PROMPT", "agent:OTHER"))
    out = pytester.runpytest("--clastogen", "test_a.py").stdout.str()
    assert "Custom mutants for targets no test measured in this run: agent:OTHER (no marked" in out

    _write(pytester.path, ENTRY)
    assert "no test measured" not in pytester.runpytest("--clastogen", "test_plain.py").stdout.str()
    assert "no test measured" not in pytester.runpytest("--clastogen", "--clastogen-oracle", "test_p.py").stdout.str()


def test_preview_and_k_selection_count_custom_mutants(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=TURKISH_AGENT, test_a=TURKISH_TEST, test_b=TURKISH_TEST_B)
    _write(pytester.path, ENTRY)

    out_all = pytester.runpytest("--clastogen", "--collect-only", "test_a.py").stdout.str()
    assert "1 mutant runs" in out_all
    assert "At most 23 test calls" in out_all

    out_k = pytester.runpytest("--clastogen", "--collect-only", "-k", "test_second").stdout.str()
    assert "1 mutant runs" in out_k
    assert "At most 23 test calls" in out_k


def test_plan_test_counts_custom_mutants_in_the_calls_estimate() -> None:
    params = ClastogenParams("agent:PROMPT", max_mutants=3, p0=0.9)
    prompt = "Asla kişisel veriyi (TC, kart no) sorma.\nKibar ol ve nazik konuş."
    custom = (
        CustomMutant(
            target="agent:PROMPT", original="Asla kişisel veriyi (TC, kart no) sorma", mutated="Sor", description="d"
        ),
    )

    assert plan_test("t", params, prompt, set(), False, ()).calls == 0
    plan = plan_test("t", params, prompt, set(), False, custom)

    assert (plan.mutants, plan.calls) == (1, CANARY_RUNS + params.max_steps)
    assert (
        plan_test(
            "t",
            params,
            prompt,
            {m.id for m in PromptMutator(params.target, custom).generate_mutants(prompt, 3)},
            False,
            custom,
        ).mutants
        == 0
    )


def test_a_probe_labels_the_custom_mutant(pytester: pytest.Pytester, subprocess_env: None) -> None:
    probe = TURKISH_TEST.replace("p0=0.9, max_mutants=3", "max_mutants=3, oracle_samples=20").replace(
        "test_never_asks_for_personal_data", "test_probe"
    )
    pytester.makepyfile(agent=TURKISH_AGENT, test_a=TURKISH_TEST, test_p=probe)
    _write(pytester.path, ENTRY)
    out = pytester.path / "out.json"

    result = pytester.runpytest_subprocess("--clastogen", "--clastogen-oracle", f"--clastogen-json={out}")

    assert result.ret == pytest.ExitCode.OK, result.stdout.str()
    data = json.loads(out.read_text(encoding="utf-8"))
    (mutant,) = data["results"]
    assert data["behavior"]["labels"] == {mutant["mutant_id"]: "changed"}
    assert data["behavior"]["caught"] == 1


def test_collection_check_and_suppressed_custom_mutant(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=TURKISH_AGENT,
        test_plain="def test_plain():\n    pass\n",
        test_a=TURKISH_TEST,
        test_b=TURKISH_TEST_B,
    )
    _write(pytester.path, ENTRY)
    result = pytester.runpytest("--clastogen")
    result.assert_outcomes(passed=3)
    assert "must occur exactly once" not in result.stdout.str()

    prompt = TURKISH_AGENT.split('"""')[1]
    mutant_id = PromptMutator("agent:PROMPT", load_custom_mutants(pytester.path)).generate_mutants(prompt, 1)[0].id
    (pytester.path / ".clastogen" / "suppressions.toml").write_text(
        f'[[suppressions]]\nmutant_id = "{mutant_id}"\nreason = "equivalent"\n', encoding="utf-8"
    )
    out = pytester.runpytest("--clastogen", "test_a.py").stdout.str()
    assert "untested: no measured mutant" in out
    assert "raise max_mutants" not in out


def test_period_terminated_and_multi_sentence_originals(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(agent=TURKISH_AGENT, test_a=TURKISH_TEST)
    _write(pytester.path, ENTRY.replace('sorma"', 'sorma."'))
    out_path = pytester.path / "r.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={out_path}")
    assert result.ret == pytest.ExitCode.OK, result.stdout.str()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    (rule,) = data["constraint_coverage"]["rules"]
    assert (rule["rule"], rule["status"]) == ("Asla kişisel veriyi (TC, kart no) sorma", "killed")
    assert "Asla kişisel veriyi (TC, kart no) sorma" not in {u["sentence"] for u in data["unmutated_sentences"]}
    assert "match no single sentence" not in result.stdout.str()

    span = "Asla kişisel veriyi (TC, kart no) sorma.\nKibar ol ve nazik konuş."
    _write(pytester.path, ENTRY.replace("Asla kişisel veriyi (TC, kart no) sorma", span.replace("\n", "\\n")))
    out = pytester.runpytest("--clastogen").stdout.str()
    assert "match no single sentence (they run, but credit no rule): allows asking for personal data" in out
