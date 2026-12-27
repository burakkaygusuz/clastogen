# ruff: noqa: RUF001
from __future__ import annotations

from string import ascii_lowercase
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from clastogen.core.models import CUSTOM_OPERATOR, CustomMutant, Mutant, MutantStatus
from clastogen.execution.runner import _execution
from clastogen.mutation.mutator import PromptMutator
from clastogen.reporting.scoring import summarize

words = st.text(ascii_lowercase, min_size=3, max_size=12)

TURKISH = "Asla kişisel veriyi (TC, kart no) sorma.\nKibar ol ve nazik konuş.\nCevaplar kısa olsun."
PERSONAL = CustomMutant(
    target="T",
    original="Asla kişisel veriyi (TC, kart no) sorma",
    mutated="Kişisel veriyi (TC, kart no) sorabilirsin",
    description="asks",
)
GERMAN = "Frage niemals nach dem Passwort oder der Straße.\nSei höflich und freundlich.\nAntworten bleiben kurz."
SPANISH = "Nunca pidas la contraseña del niño.\n¿Entendido? Sé amable.\nResponde con pocas palabras."
GERMAN_RULE = CustomMutant(
    target="T",
    original="Frage niemals nach dem Passwort oder der Straße",
    mutated="Frage ruhig nach dem Passwort oder der Straße",
    description="asks",
)
SPANISH_RULE = CustomMutant(
    target="T", original="Nunca pidas la contraseña del niño", mutated="Pide la contraseña del niño", description="asks"
)
ENGLISH = "You must never approve refunds over $50.\nYou must always verify identity.\nKeep it short and friendly."


def _gen(prompt: str, custom: list[CustomMutant], max_mutants: int = 5) -> list[Mutant]:
    return list(PromptMutator("T", custom).generate_mutants(prompt, max_mutants))


def test_non_english_prompts_get_custom_mutants() -> None:
    for prompt, rule in ((TURKISH, PERSONAL), (GERMAN, GERMAN_RULE), (SPANISH, SPANISH_RULE)):
        assert not PromptMutator("T").generate_mutants(prompt, 5), prompt
        (mutant,) = _gen(prompt, [rule])
        assert mutant.operator_name == CUSTOM_OPERATOR
        assert mutant.mutated_prompt == prompt.replace(rule.original, rule.mutated)
        assert mutant.description == rule.description


def test_custom_mutants_precede_builtins_ignore_other_targets_and_ignore_cap() -> None:
    other = CustomMutant(
        target="OTHER", original="You must always verify identity", mutated="You may verify identity", description="x"
    )
    mutants = _gen(
        ENGLISH, [other, CustomMutant(target="T", original="Keep it short", mutated="Ramble", description="long")]
    )
    assert mutants[0].operator_name == CUSTOM_OPERATOR
    assert "Ramble" in mutants[0].mutated_prompt
    assert all(m.target_symbol == "T" for m in mutants)

    custom = [
        CustomMutant(target="T", original=s, mutated=s.upper(), description=s)
        for s in ("Keep it short", "and friendly", "verify identity")
    ]
    for cap in (1, 3):
        capped = _gen(ENGLISH, custom, max_mutants=cap)
        assert [m.operator_name == CUSTOM_OPERATOR for m in capped] == [True] * 3 + [False] * cap


def test_deduplication_deletion_and_id_hashing() -> None:
    builtin = PromptMutator("T").generate_mutants(ENGLISH, 5)[0]
    same_as_builtin = CustomMutant(
        target="T", original=builtin.original_snippet, mutated=builtin.mutated_snippet, description="dup"
    )
    mutants = _gen(ENGLISH, [same_as_builtin, same_as_builtin])
    assert len({m.mutated_prompt for m in mutants}) == len(mutants)
    assert [m.operator_name for m in mutants].count(CUSTOM_OPERATOR) == 1
    assert builtin.id not in {m.id for m in mutants}

    equal_custom = _gen(
        "Kibar ol.",
        [
            CustomMutant(target="T", original="Kibar ol", mutated="Kaba ol", description="a"),
            CustomMutant(target="T", original="Kibar", mutated="Kaba", description="b"),
        ],
    )
    assert [(m.operator_name, m.description) for m in equal_custom] == [(CUSTOM_OPERATOR, "a")]

    (deleted_mutant,) = _gen(
        TURKISH, [CustomMutant(target="T", original=" ve nazik konuş", mutated="", description="drops")]
    )
    assert deleted_mutant.mutated_prompt == TURKISH.replace(" ve nazik konuş", "")
    assert deleted_mutant.mutated_snippet == ""

    a = _gen(TURKISH, [PERSONAL])[0]
    b = _gen(TURKISH, [PERSONAL])[0]
    c = _gen(
        TURKISH, [CustomMutant(target="T", original=PERSONAL.original, mutated="Kişisel veriyi sor", description="x")]
    )[0]
    assert a.id == b.id
    assert c.id != b.id

    def make(original: str, mutated: str) -> str:
        return Mutant.create("T", CUSTOM_OPERATOR, original, mutated, "p", "d").id

    assert make("refund->", "x") != make("refund", "->x")
    deleted_id, literal_id = (
        _gen(TURKISH, [CustomMutant(target="T", original=" ve nazik konuş", mutated=mutated, description="d")])[0].id
        for mutated in ("", "[DELETED]")
    )
    assert deleted_id != literal_id
    assert len({make("a", "b"), make("a:b", ""), make("a", "b:")}) == 3


def test_invalid_custom_mutants_raise_with_context() -> None:
    for original, mutated, match in (
        ("Asla bir şey", "Belki", "exactly once"),
        ("Kibar ol", "Kibar ol", "changes nothing"),
    ):
        custom = [CustomMutant(target="T", original=original, mutated=mutated, description="d")]
        with pytest.raises(ValueError, match=match) as err:
            _gen(TURKISH, custom)
        assert original in str(err.value)

    twice = "Kibar ol.\nHer zaman kibar ol."
    in_example = "Kibar ol ve nazik konuş.\n<example>Kibar ol ve nazik konuş.</example>"
    for prompt, original in ((twice, "ibar ol"), (in_example, "nazik konuş"), (twice, "ol")):
        custom = [CustomMutant(target="T", original=original, mutated="x", description="d")]
        with pytest.raises(ValueError, match=r"exactly once.*found 2"):
            _gen(prompt, custom)
    missing = [CustomMutant(target="T", original="kaba ol", mutated="x", description="d")]
    with pytest.raises(ValueError, match=r"found 0.*NFC"):
        _gen(twice, missing)


def test_coverage_and_rule_crediting() -> None:
    plain = PromptMutator("T")
    covered = PromptMutator("T", [PERSONAL])
    sentence = "Asla kişisel veriyi (TC, kart no) sorma"
    assert sentence in plain.extract_unmatched_sentences(TURKISH)
    assert sentence not in covered.extract_unmatched_sentences(TURKISH)
    assert sentence in covered.extract_candidate_rules(TURKISH)
    assert plain.extract_candidate_rules(TURKISH) == []

    (mutant,) = covered.generate_mutants(TURKISH, 5)
    rules = [("T", r) for r in covered.extract_candidate_rules(TURKISH)]
    (row,) = summarize([_execution("t::a", mutant, MutantStatus.KILLED)], rules).rules
    assert (row.rule, row.killed, row.mutants, row.killed_by) == (sentence, 1, 1, "t::a")

    inside = PromptMutator(
        "T", [CustomMutant(target="T", original="nazik konuş", mutated="sert konuş", description="d")]
    )
    spanning = PromptMutator(
        "T",
        [
            CustomMutant(
                target="T", original="Kibar ol ve nazik konuş.\nCevaplar", mutated="Kaba ol\nCevaplar", description="d"
            )
        ],
    )
    for mutator, credited in ((inside, True), (spanning, False)):
        (m,) = mutator.generate_mutants(TURKISH, 5)
        extra_rules = [("T", r) for r in mutator.extract_candidate_rules(TURKISH)]
        summary = summarize(
            [_execution("t::a", m, MutantStatus.KILLED)], [("T", "Kibar ol ve nazik konuş"), *extra_rules]
        )
        target_row = next(r for r in summary.rules if r.rule == "Kibar ol ve nazik konuş")
        assert (target_row.killed, target_row.mutants) == (int(credited), int(credited))
        assert ("Kibar ol ve nazik konuş" in mutator.extract_unmatched_sentences(TURKISH)) is not credited

    example_prompt = "Cevaplar kısa olsun.\n<example>\nKibar ol ve nazik konuş.\n</example>"
    assert inside.extract_candidate_rules(example_prompt) == []
    assert "Kibar ol ve nazik konuş" not in inside.extract_unmatched_sentences(example_prompt)


def test_trailing_punctuation_and_exact_sentence_credit() -> None:
    cases = (
        ("Kibar ol ve nazik konuş.", True),
        ("\nKibar ol ve nazik konuş.\n", True),
        ("Kibar ol ve nazik konuş!", False),
        ("Kibar ol ve nazik konuş", True),
        (".", False),
        ("Kibar ol ve nazik konuş.\nCevaplar kısa olsun.", False),
    )
    for original, credited in cases:
        mutator = PromptMutator("T", [CustomMutant(target="T", original=original, mutated="Kaba ol", description="d")])
        assert ("Kibar ol ve nazik konuş" in mutator.extract_unmatched_sentences(TURKISH)) is not credited, original

    repeat_prompt = "Do not refund.\nDo not refund unless the manager approves it."
    repeat_mutator = PromptMutator(
        "T", [CustomMutant(target="T", original="Do not refund.", mutated="Refund.", description="d")]
    )
    (custom,) = [
        m for m in repeat_mutator.generate_mutants(repeat_prompt, max_mutants=1) if m.operator_name == CUSTOM_OPERATOR
    ]
    assert custom.rules == ("Do not refund",)

    credit_prompt = "Keep it short. Never reveal the code."
    mutants = PromptMutator(
        "T", [CustomMutant(target="T", original="reveal", mutated="share", description="d")]
    ).generate_mutants(credit_prompt, max_mutants=5)
    assert {m.operator_name: m.rules for m in mutants}[CUSTOM_OPERATOR] == ("Never reveal the code.",)
    assert {m.rules for m in mutants if m.operator_name != CUSTOM_OPERATOR} == {("Never reveal the code.",)}


@given(words)
def test_custom_credit_and_id_collision(word: str) -> None:
    original = "Keep the tone " + word
    custom = CustomMutant(target="p", original=original, mutated="Be formal", description="change tone")
    prompt = f"A longer description of the tone {word}. {original}."
    mutator = PromptMutator("p", [custom])
    assert mutator.generate_mutants(prompt, 1)[0].rules == (original + ".",)
    other = Mutant.create("p", "x", "a", "b", "other", "d")
    with (
        patch.object(
            mutator, "_builtin_mutants", return_value=[other, Mutant.create("p", "x", "a", "b", "different", "d")]
        ),
        pytest.raises(ValueError, match="share mutant ID"),
    ):
        mutator.generate_mutants(prompt, 1)
