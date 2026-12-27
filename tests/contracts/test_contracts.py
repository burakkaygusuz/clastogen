"""Compatibility checks for the contracts that cross module or release boundaries."""

import inspect
import json
import re
from dataclasses import MISSING, fields
from itertools import accumulate, product
from operator import mul
from pathlib import Path

import clastogen
from clastogen import SPRT, Decision, Mutant, SPRTConfig
from clastogen.core.config import ClastogenParams
from clastogen.core.custom_mutants import load_custom_mutants
from clastogen.core.models import MutantStatus
from clastogen.core.suppressions import load_suppressions
from clastogen.demo.mock_agent import call_banking_agent
from clastogen.mutation.mutator import PromptMutator
from clastogen.reporting.format import KILL_HINTS
from clastogen.reporting.render import render_json
from clastogen.reporting.scoring import summarize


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


EVERY_OPERATOR_PROMPT = """# Refunds
You must never approve refunds over $50 unless a manager agrees.
Reply in at most 3 sentences to every customer.

# Example
User: refund me. Agent: I need approval first.

# Tone
Stay calm, polite and friendly in all replies, whatever the customer writes to you."""


def test_builtin_mutant_ids_are_stable() -> None:
    """Users save these IDs in .clastogen/suppressions.toml."""
    mutants = PromptMutator("app:PROMPT").generate_mutants(EVERY_OPERATOR_PROMPT, 40)
    assert {m.id: m.operator_name for m in mutants} == {
        "31b1827b2634": "delete_section",
        "a3f4458a9978": "change_threshold",
        "61c252d07622": "change_threshold",
        "e630d29a55de": "delete_example",
        "9c185f1a2c3a": "drop_exception",
        "616b6a9028e6": "flip_comparator",
        "1719729ed990": "invert_negation",
        "cd1543bda794": "scope_swap",
        "f6d31e7f43d8": "weaken_modal",
        "0d3730fb1842": "delete_constraint",
        "bb2c6c0cdc54": "delete_constraint",
    }
    assert {m.operator_name for m in mutants} == set(KILL_HINTS)


def test_json_report_keys_are_stable() -> None:
    report = json.loads(render_json(summarize([]), [], []))
    assert " ".join(report) == (
        "mutation_score mutation_score_ci95 total_mutants counts tests_per_target calls fixed_calls by_operator "
        "constraint_coverage unmutated_sentences results executions baselines"
    )


def test_public_parameters_are_stable() -> None:
    """Callers may pass these by name or by position."""
    regression = "baseline_fn candidate_fn confidence sample_count paired description"
    evaluation = "evaluator min_rate tolerance confidence max_samples description"
    expected = {
        "SPRT": "config",
        "Mutant": "id target_symbol operator_name original_snippet mutated_snippet mutated_prompt description rules",
        "PassRateResult": "passed observed_rate sample_count success_count ci_lower ci_upper confidence decided description",
        "PromptMutator": "target_symbol custom",
        "RegressionResult": "regressed p_value test_name baseline_rate candidate_rate sample_count description",
        "SPRTConfig": "alpha beta p0 p1 max_steps",
        "SPRTResult": "decision sample_count cumulative_llr passes",
        "assert_no_regression": regression,
        "assert_pass_rate": evaluation,
        "compute_wilson_interval": "successes total confidence",
        "evaluate_pass_rate": evaluation,
        "evaluate_regression": regression,
        "override_prompt": "target_spec mutated_text",
    }
    assert set(clastogen.__all__) == {*expected, "Decision"}
    actual = {name: " ".join(inspect.signature(getattr(clastogen, name)).parameters) for name in expected}
    assert actual == expected


def test_guide_tables_match_the_code() -> None:
    guide = (Path(__file__).resolve().parents[2] / "docs/guide.md").read_text(encoding="utf-8")
    statuses = guide.partition("| Status ")[2].partition("\n\n")[0]
    assert re.findall(r"^\| `([A-Z]+)`", statuses, re.MULTILINE) == list(MutantStatus)

    settings = guide.partition("| Setting ")[2].partition("\n\n")[0]
    documented = dict(re.findall(r"^\| `(\w+)`\s+\| (\S+)", settings, re.MULTILINE))
    defaults = {f.name: f.default for f in fields(ClastogenParams) if f.default is not MISSING}
    assert {k: None if v in ("Measured", "`None`") else float(v) for k, v in documented.items()} == defaults
