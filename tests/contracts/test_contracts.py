"""Compatibility checks for the contracts that cross module or release boundaries."""

import re
from itertools import accumulate, product
from operator import mul
from pathlib import Path

from clastogen import SPRT, Decision, Mutant, SPRTConfig
from clastogen.core.custom_mutants import load_custom_mutants
from clastogen.core.suppressions import load_suppressions
from clastogen.demo.mock_agent import call_banking_agent
from clastogen.mutation.mutator import PromptMutator


def test_custom_mutant_and_suppression_contracts(tmp_path: Path) -> None:
    unicode_root = tmp_path / "unicode"
    unicode_folder = unicode_root / ".clastogen"
    unicode_folder.mkdir(parents=True)
    (unicode_folder / "suppressions.toml").write_text(
        '[[suppressions]]\nmutant_id="6a811d2b7032"\nreason="verified equivalent"\n', encoding="utf-8"
    )
    suppressed = load_suppressions(unicode_root)
    for context in ("first", "second"):
        mutant = Mutant.create("shop:POLICY", "custom", 'Ödeme, "onay"', "reddet", context, context)
        assert mutant.id in suppressed

    cap_root = tmp_path / "cap"
    cap_folder = cap_root / ".clastogen"
    cap_folder.mkdir(parents=True)
    (cap_folder / "mutants.toml").write_text(
        '[[mutants]]\ntarget="app:POLICY"\noriginal="Kibar konuş."\nmutated=""\ndescription="drops politeness"',
        encoding="utf-8",
    )
    prompt = "Kibar konuş. Never share personal data."
    custom = load_custom_mutants(cap_root)
    mutants = PromptMutator("app:POLICY", custom).generate_mutants(prompt, max_mutants=1)
    assert [m.operator_name for m in mutants] == ["custom", "delete_constraint"]
    assert mutants[0].rules == ("Kibar konuş",)

    guide_root = tmp_path / "guide"
    guide_folder = guide_root / ".clastogen"
    guide_folder.mkdir(parents=True)
    guide = (Path(__file__).resolve().parents[2] / "docs/guide.md").read_text(encoding="utf-8")
    for name in ("mutants", "suppressions"):
        blocks = re.findall(rf"^```toml\n(\[\[{name}\]\].*?)^```", guide, re.MULTILINE | re.DOTALL)
        assert blocks, name
        (guide_folder / f"{name}.toml").write_text("\n".join(blocks), encoding="utf-8")
    assert load_suppressions(guide_root)
    for entry in load_custom_mutants(guide_root):
        (mutant,) = PromptMutator(entry.target, [entry]).custom_mutants(entry.original)
        assert mutant.mutated_prompt == entry.mutated


def test_mock_agent_fallback_greeting() -> None:
    assert call_banking_agent("Hello there") == "Thank you for contacting customer support. How can I assist you?"


def test_sprt_stops_at_first_boundary_or_returns_inconclusive() -> None:
    engine = SPRT(SPRTConfig(max_steps=8))
    for stream in product((True, False), repeat=8):
        outcomes = iter(stream)
        result = engine.run_evaluator(outcomes.__next__)
        # Independent likelihood ratio in probability space, H1 versus H0.
        ratios = accumulate((2 / 3 if passed else 4 for passed in stream), mul)
        expected = Decision.INCONCLUSIVE
        step = 0
        for ratio in ratios:
            step += 1
            if ratio >= 18 or ratio <= 0.10 / 0.95:
                expected = Decision.KILLED if ratio >= 18 else Decision.SURVIVED
                break
        assert (result.decision, result.sample_count) == (expected, step)
        assert tuple(outcomes) == stream[step:]
