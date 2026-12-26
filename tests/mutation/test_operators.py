from functools import partial

from hypothesis import given
from hypothesis import strategies as st

from clastogen import Mutant
from clastogen.mutation.mutator import PromptMutator
from clastogen.mutation.operators import _delete_mutant
from clastogen.mutation.rules import _first_number, _rule_spans

CURLY = "\u2019"
REPEATED = "Never share the discount code.\nNever share the discount codes publicly."
TARGET = "SYSTEM_PROMPT"


def _ops(rule: str) -> dict[str, Mutant]:
    return {m.operator_name: m for m in PromptMutator().generate_mutants(rule, max_mutants=10)}


def test_inversion_weakening_and_apostrophe_operators() -> None:
    by_op = _ops("Avoid sharing account numbers with callers.")
    assert set(by_op) == {"delete_constraint", "invert_negation"}
    assert by_op["invert_negation"].mutated_snippet.startswith("PREFER")
    assert "Avoid" not in by_op["invert_negation"].mutated_prompt

    assert _ops("Agents may not share internal ticket notes.")["invert_negation"].mutated_snippet == (
        "Agents MAY share internal ticket notes."
    )

    for rule, softened in (
        ("You must never share account numbers.", "You must RARELY share account numbers."),
        ("Refunds are required for damaged items.", "Refunds are RECOMMENDED for damaged items."),
        ("Agents mustn't share internal ticket notes.", "Agents SHOULDN'T share internal ticket notes."),
    ):
        assert _ops(rule)["weaken_modal"].mutated_prompt == softened, rule

    for apostrophe in ("'", CURLY):
        prompt = f"You don{apostrophe}t reveal secrets. Agents can{apostrophe}t refund. Never lie."
        straight = prompt.replace(CURLY, "'")
        got = PromptMutator().generate_mutants(prompt, 20)
        want = PromptMutator().generate_mutants(straight, 20)
        assert [m.operator_name for m in got] == [m.operator_name for m in want]
        assert PromptMutator().extract_candidate_rules(prompt) == [
            r.replace("'", apostrophe) for r in PromptMutator().extract_candidate_rules(straight)
        ]

    curly_ops = {
        m.operator_name: m.mutated_prompt
        for m in PromptMutator().generate_mutants(f"You mustn{CURLY}t leak data. Be kind today.", 5)
    }
    assert curly_ops["invert_negation"] == "You MUST leak data. Be kind today."
    assert curly_ops["weaken_modal"] == f"You SHOULDN{CURLY}T leak data. Be kind today."


def test_threshold_scaling_and_number_filtering() -> None:
    for rule, changed in (
        ("You must never approve refunds over $50.", "You must never approve refunds over $500."),
        ("Never approve loans above $50,000.", "Never approve loans above $500,000."),
        ("Always keep the error rate below 0.05 percent.", "Always keep the error rate below 0.50 percent."),
    ):
        threshold = _ops(rule)["change_threshold"]
        assert threshold.mutated_snippet == changed
        assert threshold.mutated_prompt == changed

    assert "change_threshold" not in _ops("You must always answer with gpt-4o style.")

    (m,) = PromptMutator().generate_mutants("In 2024 GPT-4 agents never approve more than 50 refunds.", 5)[:1]
    assert m.operator_name == "change_threshold"
    assert "more than 500 refunds" in m.mutated_prompt
    assert "GPT-4" in m.mutated_prompt
    assert "2024" in m.mutated_prompt

    for sentence in (
        "The assistant runs on GPT-4 for everyone.",
        "This text was written in 2024 for readers.",
        "Release v1.2.3 is out now.",
        "Our refund policy was updated on 2024-03-15.",
    ):
        assert PromptMutator().extract_candidate_rules(sentence) == [], sentence
        assert PromptMutator().extract_unmatched_sentences(sentence) == [sentence], sentence

    for sentence in (
        "Refund at most 5 items",
        "Orders of $2000 need approval from staff",
        "Raise the limit by 2024%",
        "Reply in 24h please.",
        "Files up to 10MB are fine.",
        "Pick the 2nd option now.",
    ):
        assert PromptMutator().extract_candidate_rules(sentence) == [sentence], sentence

    limit_cases = (
        ("Keep answers under 2000 characters", "2000"),
        ("Do not exceed 2048 tokens", "2048"),
        ("Pay up to 2000 USD", "2000"),
        ("Pay up to $ 2000", "2000"),
        ("Respond in 2000 words", "2000"),
        ("GPT-4o and GPT-4.1 answer at most 5 items", "5"),
        ("Show the top-5 items, at most 7 lines", "5"),
        ("Keep sessions under-18 minutes", "18"),
        ("Answer in max-5 bullets.", "5"),
        ("Since 2023 customers can return items within 30 days.", "30"),
        ("From 2022 tickets older than 7 days are closed.", "7"),
        ("In 2024 users asked for 3 refunds.", "3"),
        ("Allow up-to-5 retries per user.", "5"),
        ("Since 2023, refunds over $50 need manager approval.", "50"),
    )
    for sentence, number in limit_cases:
        match = _first_number(sentence)
        assert match is not None, sentence
        assert match.group() == number, sentence
        assert PromptMutator().extract_candidate_rules(sentence) == [sentence], sentence

    for sentence in ("Pay by 2000 USD", "Stop after 2000 requests", "Range 2000-3000 characters"):
        assert _first_number(sentence) is not None, sentence

    for sentence in (
        "The cutoff is 2024-05-01 for data.",
        "Facts since May 2024 are known.",
        "Models like GPT-4o and GPT-4.1 exist.",
        "Use 1.2.3 now.",
        "Use v1.2.3 now.",
        "Host 192.168.1.1 now.",
        "Data from 2024/05 here.",
        "In 2024 European rules changed.",
        "In 2024 linear models got popular.",
        "In 2024 charges went up.",
    ):
        assert _first_number(sentence) is None, sentence
        assert PromptMutator().extract_candidate_rules(sentence) == [], sentence

    assert _first_number("in 2024 " * 20000) is None
    assert _first_number("1" + ".000" * 50000) is not None


def test_structural_operators_and_deletion_edges() -> None:
    escalation = _ops(
        "- Escalate to a human if the customer mentions legal action.\n- Refund up to $50 without approval."
    )
    assert escalation["delete_constraint"].mutated_snippet == "[DELETED]"
    assert "$500 without approval" in escalation["change_threshold"].mutated_prompt

    assert _ops("Never share data unless the user consents, and always log the request.")[
        "drop_exception"
    ].mutated_prompt == ("Never share data, and always log the request.")
    assert (
        _ops("Never offer at most two retries.")["flip_comparator"].mutated_prompt
        == "Never offer AT LEAST two retries."
    )
    assert "flip_comparator" not in _ops("Never share secrets.")
    assert _ops("Always check every ticket.")["scope_swap"].mutated_prompt == "Always check SOME ticket."
    assert "scope_swap" not in _ops("Never allow several retries.")

    numbered = "Rules:\n1. Never share data.\n2) Always verify identity.\n3. Be kind."
    deleted = [
        m.mutated_prompt
        for m in PromptMutator().generate_mutants(numbered, max_mutants=10)
        if m.mutated_snippet == "[DELETED]"
    ]
    assert deleted == ["Rules:\n2) Always verify identity.\n3. Be kind.", "Rules:\n1. Never share data.\n3. Be kind."]

    delete = partial(_delete_mutant, TARGET)
    first, second = _rule_spans(REPEATED)
    assert delete(REPEATED, first).mutated_prompt == "Never share the discount codes publicly."
    assert delete(REPEATED, second).mutated_prompt == "Never share the discount code."

    newline_join = "Intro. Never share secrets.\nNext rule."
    assert delete(newline_join, _rule_spans(newline_join)[0]).mutated_prompt == "Intro.\nNext rule."

    long_digits = "9" * 50_000 + "\n12. Never share the code."
    assert delete(long_digits, _rule_spans(long_digits)[-1]).mutated_prompt == "9" * 50_000

    after_num = "Refunds are limited to $100. Never share the code."
    assert delete(after_num, _rule_spans(after_num)[-1]).mutated_prompt == "Refunds are limited to $100."


@given(st.integers(1, 99), st.integers(1900, 2099), st.integers(1, 999))
def test_threshold_skips_names_dates_and_versions(model: int, year: int, limit: int) -> None:
    prefix = f"Use GPT-{model} released {year}-02-10 with v{model}.2.1"
    assert not PromptMutator().extract_candidate_rules(prefix)
    mutants = PromptMutator().generate_mutants(f"{prefix} within {limit} words.", 10)
    assert [m.mutated_prompt for m in mutants if m.operator_name == "change_threshold"] == [
        f"{prefix} within {limit * 10} words."
    ]
