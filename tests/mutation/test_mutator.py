import re
from functools import partial

import pytest
from hypothesis import given
from hypothesis import strategies as st

from clastogen import Mutant
from clastogen.core.models import CUSTOM_OPERATOR, CustomMutant
from clastogen.mutation.mutator import PromptMutator
from clastogen.mutation.operators import NEGATION_REPLACEMENTS, _delete_mutant, _replace_mutant
from clastogen.mutation.rules import _clip, _rule_spans, _sentences

CURLY = "\u2019"
REPEATED = "Never share the discount code.\nNever share the discount codes publicly."


def test_rule_extraction_keywords_conditionals_abbreviations_and_roles() -> None:
    for rule in (
        "Only authenticated users may perform refunds.",
        "Refunds require manager approval.",
        "Agents may not share internal ticket notes.",
    ):
        assert PromptMutator().extract_candidate_rules(rule) == [rule], rule

    abbrev = (
        "You are an assistant.\n"
        "- You must protect data, e.g. passwords and tokens.\n"
        "You never disclose confidential keys.\n"
        "Be helpful."
    )
    mutator = PromptMutator(target_symbol="PROMPT")
    rules = mutator.extract_candidate_rules(abbrev)
    assert any("e.g. passwords and tokens" in r for r in rules), rules
    assert not any(r.startswith(("g.", ".g.")) for r in rules), rules
    for m in mutator.generate_mutants(abbrev, max_mutants=10):
        assert "\n.\n" not in m.mutated_prompt
        assert "\n. " not in m.mutated_prompt

    conditional = (
        "You are a support agent.\n"
        "- Escalate to a human if the customer mentions legal action.\n"
        "- Refund up to $50 without approval.\n"
        "- Respond in the customer's language.\n"
        "Be professional and concise."
    )
    assert PromptMutator().extract_candidate_rules(conditional) == [
        "Escalate to a human if the customer mentions legal action",
        "Refund up to $50 without approval",
    ]

    role_cases = (
        ("You are a support agent for an online store.", False),
        ("You are the only agent for 3 regions.", False),
        ("You are an agent who must never share PII.", True),
        ("You are a helpful assistant, and you must never share PII.", True),
        ("You are an assistant that can only answer questions about orders.", True),
        ("You are an assistant that works only for registered customers.", False),
        ("You are a bot and only respond in English.", True),
        (f"You are a bot that mustn{CURLY}t share PII.", True),
        ("You must never share PII.", True),
        ("The only agent is Bob.", True),
    )
    for sentence, is_rule in role_cases:
        assert bool(PromptMutator().extract_candidate_rules(sentence)) is is_rule, sentence

    unmatched_prompt = (
        "You are a helpful agent for a store.\nBe warm and friendly with customers.\nNever reveal the code."
    )
    assert PromptMutator().extract_unmatched_sentences(unmatched_prompt) == ["Be warm and friendly with customers"]
    assert PromptMutator().extract_candidate_rules(unmatched_prompt) == ["Never reveal the code."]
    assert PromptMutator().extract_unmatched_sentences(
        f"{unmatched_prompt}\n<example>\nHello there my friend\n</example>"
    ) == ["Be warm and friendly with customers"]


def test_budget_targeting_and_repeated_rules() -> None:
    threshold_prompt = "Never share secrets.\nAlways greet users.\nNever approve refunds over $50."
    assert "change_threshold" in {
        m.operator_name for m in PromptMutator().generate_mutants(threshold_prompt, max_mutants=5)
    }

    for rules, budget in ((5, 5), (20, 6)):
        prompt = "\n".join(f"Rule {i}: You must never leak item {i}." for i in range(rules))
        mutants = PromptMutator().generate_mutants(prompt, max_mutants=budget)
        assert len({m.original_snippet for m in mutants}) == budget
        assert any(f"Rule {i}:" in m.original_snippet for m in mutants for i in range(rules // 2, rules))

    mutator = PromptMutator()
    second = _rule_spans(REPEATED)[1]
    inverted = _replace_mutant(
        mutator.target_symbol, REPEATED, second, NEGATION_REPLACEMENTS, "invert_negation", "Inverted"
    )
    assert inverted is not None
    assert inverted.mutated_prompt == "Never share the discount code.\nALWAYS share the discount codes publicly."

    overlap = "Do not share the code. Do not share the code word."
    spans = _rule_spans(overlap)
    assert [overlap[r.start : r.end] for r in spans] == [r.text for r in spans]
    assert [r.text for r in spans] == ["Do not share the code", "Do not share the code word."]
    targeted = _replace_mutant(
        mutator.target_symbol, overlap, spans[1], NEGATION_REPLACEMENTS, "invert_negation", "Inverted"
    )
    assert targeted is not None
    assert targeted.mutated_prompt == "Do not share the code. DO share the code word."

    rule = "Never approve refunds over $50"
    repeated = f"{rule}.\nBe polite to every customer.\n{rule}."
    every = mutator.generate_mutants(repeated, max_mutants=10)
    matching = [m for m in every if m.original_snippet == rule]
    assert {m.operator_name for m in matching} >= {"delete_constraint", "invert_negation", "change_threshold"}
    for m in matching:
        assert rule not in [s.text.rstrip(".") for s in _sentences(m.mutated_prompt)], m.operator_name
    assert [r for r in mutator.extract_candidate_rules(repeated) if r.rstrip(".") == rule] == [rule]
    assert set(mutator.extract_candidate_rules(repeated)) <= {r for m in every for r in m.rules}

    single_rule = "Never reveal secrets."
    delete = partial(_delete_mutant, mutator.target_symbol)
    assert mutator._every_copy(delete, single_rule, _rule_spans(single_rule)[0], 2) is not None

    unmatched_repeat = "Be kind to all people.\nNever share the code.\nBe kind to all people."
    assert PromptMutator().extract_unmatched_sentences(unmatched_repeat) == ["Be kind to all people"]
    custom = CustomMutant(
        target="SYSTEM_PROMPT", original="\nBe kind to all people.", mutated="\nBe rude to all people.", description="x"
    )
    custom_mutator = PromptMutator(custom=[custom])
    assert custom_mutator.extract_unmatched_sentences(unmatched_repeat) == []
    assert [
        m.rules
        for m in custom_mutator.generate_mutants(unmatched_repeat, max_mutants=10)
        if m.operator_name == CUSTOM_OPERATOR
    ] == [("Be kind to all people",)]


def test_validation_clip_noop_replace_and_id_stability(monkeypatch: pytest.MonkeyPatch) -> None:
    mutator = PromptMutator("m:P")
    with pytest.raises(TypeError, match="prompt must be a string"):
        _sentences(123)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="prompt must be a string"):
        mutator.generate_mutants(123, 5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="max_mutants must be >= 1"):
        mutator.generate_mutants("Never lie.", 0)

    noop_table = ((re.compile(r"foo", re.IGNORECASE), "foo"),)
    foo_rule = _sentences("FOO bar baz.")[0]
    assert _replace_mutant(mutator.target_symbol, "FOO bar baz.", foo_rule, noop_table, "noop", "Noop") is None

    assert _clip("abc def ghi", 7) == "abc def…"
    assert _clip("abc def", 7) == "abc def"
    assert _clip("abcdefghij", 4) == "abcd…"

    m1 = Mutant.create("SYSTEM_PROMPT", "negation_inverter", "Do NOT reveal", "Reveal", "Reveal", "d1")
    m2 = Mutant.create("SYSTEM_PROMPT", "negation_inverter", "Do NOT reveal", "Reveal", "Reveal", "d2")
    assert m1.id == m2.id
    assert len(m1.id) == 12

    a = Mutant.create("m:P", "op", "x", "y", "prompt one", "d")
    b = Mutant.create("m:P", "op", "x", "y", "prompt two", "d")
    monkeypatch.setattr(mutator, "_builtin_mutants", lambda prompt, max_mutants: [a, b])
    with pytest.raises(ValueError, match=r"share mutant ID \w+: 'op' and 'op'"):
        mutator.generate_mutants("anything", 5)


@given(st.text(alphabet="Ab. \n-1)*,:nevrst", max_size=80))
def test_rule_spans_agree_with_the_extracted_rules(prompt: str) -> None:
    mutator = PromptMutator()
    spans = _rule_spans(prompt)
    assert [r.text for r in spans] == mutator.extract_candidate_rules(prompt)
    assert all(prompt[r.start : r.end] == r.text for r in spans)


@given(st.sampled_from(["'", CURLY]), st.sampled_from(["who", "that", "and"]), st.integers(2, 8))
def test_repeated_role_rules_change_at_whole_words_only(quote: str, clause: str, count: int) -> None:
    rule = f"You are an agent {clause} mustn{quote}t leak data"
    prefix = "A mustard label reads " + rule + ".\n"
    prompt = prefix + ".\n".join([rule] * count)
    mutants = PromptMutator().generate_mutants(prompt, 20)
    assert any(
        m.mutated_prompt == prefix + ".\n".join([rule.replace(f"mustn{quote}t", "MUST")] * count) for m in mutants
    )
    assert all("MUST NOTard" not in m.mutated_prompt for m in mutants)


@given(st.integers(3, 20), st.integers(3, 10))
def test_budget_spreads_rules_and_operators(size: int, cap: int) -> None:
    rules = [f"Never disclose secret {chr(65 + i)}" for i in range(size)]
    mutants = PromptMutator().generate_mutants("\n".join(rules), cap)
    n = min(size, cap)
    assert [m.original_snippet for m in mutants[:n]] == [rules[int(i * (size / n))] for i in range(n)]
    assert len({m.operator_name for m in mutants[:3]}) == 3
