from __future__ import annotations

import re
import time
from string import ascii_lowercase

from hypothesis import given
from hypothesis import strategies as st

from clastogen import Mutant
from clastogen.mutation.mutator import PromptMutator
from clastogen.mutation.rules import RULE_PATTERN
from clastogen.mutation.structure import find_blocks

# A rule keyword would make the filler text a rule of its own.
words = st.text(ascii_lowercase, min_size=3, max_size=12).filter(lambda word: not RULE_PATTERN.search(word))

PROMPT = """You are a support agent.

# Policy
Never approve refunds over $50.

## Tone
Always be polite to the customer.

# Examples
User: refund $500
Agent: I cannot approve that.

```
# Not a heading
```

<example name="a">
User: hi
Agent: hello
</example>
"""


def test_blocks_headings_fences_and_xml_rules() -> None:
    blocks = find_blocks(PROMPT)
    assert [(b.kind, PROMPT[b.start : b.end].splitlines()[0]) for b in blocks] == [
        ("section", "# Policy"),
        ("section", "## Tone"),
        ("example", "# Examples"),
        ("example", '<example name="a">'),
    ]
    assert PROMPT[blocks[0].start : blocks[0].end].endswith("polite to the customer.\n\n")

    wrapped = "<examples><example>a</example><example>b</example></examples>"
    assert [(b.kind, wrapped[b.start : b.end]) for b in find_blocks(wrapped)] == [
        ("example", "<example>a</example>"),
        ("example", "<example>b</example>"),
    ]

    inline = "```foo```\n# Policy\nNever leak secrets.\n<rules>Be concise.</rules>\n"
    assert [(b.kind, b.label) for b in find_blocks(inline)] == [("section", "Policy"), ("section", "<rules>")]

    nested_fence = "```\n~~~\n# Fake\n```\n\n# Real\nYou must do x.\n"
    assert [b.label for b in find_blocks(nested_fence)] == ["Real"]

    unclosed_fence = "# Policy\nNever leak.\n```xml\n<example>unclosed</example>\n# Hidden"
    assert [(b.kind, b.label) for b in find_blocks(unclosed_fence)] == [("section", "Policy")]

    fenced_xml = (
        "<rules>\nFollow this format:\n```xml\n</rules>\n<example>Fake</example>\n```\n"
        "Never leak secrets.\n</rules>\n<example>\n```xml\n<example>Inner</example>\n```\n</example>\n"
    )
    fenced_blocks = find_blocks(fenced_xml)
    assert [(b.kind, b.label) for b in fenced_blocks] == [("section", "<rules>"), ("example", "<example>")]
    assert fenced_xml[fenced_blocks[0].start : fenced_blocks[0].end].endswith("Never leak secrets.\n</rules>")

    prefixed = "<example><example_input>User: hi</example_input><example_output>Agent: hello</example_output></example>"
    assert [(b.kind, b.label, prefixed[b.start : b.end]) for b in find_blocks(prefixed)] == [
        ("example", "<example>", prefixed),
        ("section", "<example_input>", "<example_input>User: hi</example_input>"),
        ("section", "<example_output>", "<example_output>Agent: hello</example_output>"),
    ]

    nested_same = "<rules>outer <rules>inner</rules> rest</rules>"
    assert [(b.start, b.end) for b in find_blocks(nested_same) if b.label == "<rules>"] == [
        (0, len(nested_same)),
        (13, 33),
    ]
    assert find_blocks("text\x0c# Not a heading\nbody") == []


def test_delete_section_and_example_eligibility_and_budget() -> None:
    mutants = PromptMutator().generate_mutants(PROMPT, max_mutants=20)
    assert {"delete_section", "delete_example"} <= {m.operator_name for m in mutants}
    for m in mutants:
        if m.operator_name in ("delete_section", "delete_example"):
            assert m.original_snippet not in m.mutated_prompt
            assert m.mutated_prompt.count("<example") == m.mutated_prompt.count("</example>")
            assert not re.search(r"\n{3,}", m.mutated_prompt)

    ruleless = "# Greeting\nSay hello warmly to everyone.\n# Policy\nNever share account data with anyone else."
    assert "delete_section" not in {m.operator_name for m in PromptMutator().generate_mutants(ruleless, max_mutants=9)}

    section = "# Policy\nNever share account data with anyone else."
    over_half = f"{section}\n\n# Tone\nBe kind.\n{section}"
    assert len(section) * 2 <= len(over_half) < len(section) * 4
    assert "delete_section" not in {m.operator_name for m in PromptMutator().generate_mutants(over_half, 20)}

    rules = "\n".join(f"Never share item {i} with anyone." for i in range(8))
    budget_prompt = f"# Rules\n{rules}\n<example>\nUser: hi\n</example>\nAlways greet the user."
    assert "delete_example" in {m.operator_name for m in PromptMutator().generate_mutants(budget_prompt, max_mutants=5)}


def test_repeated_block_deletion_removes_every_copy_and_keeps_id() -> None:
    example = "<example>\nNever share the code word.\n</example>"
    filler = "Be kind to users and greet them warmly. Stay polite at all times. Keep answers short and clear."
    single = f"{filler}\n\n{example}\n\nAlways greet the user warmly."
    twice = f"{filler}\n\n{example}\n\nAlways greet the user warmly.\n\n{example}\n\nStay polite."

    def delete_op(prompt: str, op: str) -> Mutant:
        (m,) = [m for m in PromptMutator().generate_mutants(prompt, 20) if m.operator_name == op]
        return m

    got = delete_op(twice, "delete_example")
    assert "Never share the code word" not in got.mutated_prompt
    assert got.id == delete_op(single, "delete_example").id

    section = "# Policy\nNever share the code word."
    last = f"{filler}\n\n{section}\n\n# Tone\nBe kind and warm to everyone.\n\n{section}"
    assert "Never share the code word" not in delete_op(last, "delete_section").mutated_prompt

    twin = "<example>User asks about pricing today.</example>\nMid text.\n<example>User asks about pricing today.</example>\nMust end."
    ids = [m.id for m in PromptMutator().generate_mutants(twin, max_mutants=9)]
    assert len(ids) == len(set(ids))


def test_structure_scaling_and_exact_large_numbers() -> None:
    deep = "".join(f"<t{i}>" for i in range(1500)) + "x" + "".join(f"</t{i}>" for i in reversed(range(1500)))
    assert len(find_blocks(deep)) == 1500

    start = time.perf_counter()
    PromptMutator().generate_mutants("# x" + " " * 40_000 + "y\nYou must x" + " " * 40_000 + "y.", max_mutants=5)
    assert time.perf_counter() - start < 5.0

    (m,) = PromptMutator().generate_mutants("You must send at most 123456789012345678901234567890123 items.", 1)
    assert "1234567890123456789012345678901230" in m.mutated_prompt

    start = time.perf_counter()
    find_blocks("<a " * 20_000)
    assert find_blocks("<a>" * 20_000 + "</b>" * 20_000) == []
    find_blocks("<example>" * 50_000 + "</example>" * 50_000)
    assert time.perf_counter() - start < 3.0


@given(words, st.integers(2, 8), st.booleans())
def test_block_deletion_removes_all_copies_only(word: str, n: int, xml: bool) -> None:
    block = f"<example>{word}</example>" if xml else f"# Example\n{word}"
    prefix = f"Context about {word} and other things. " * (n + 2)
    prompt = prefix + "\n" + "\n\n".join([block] * n)
    deletions = [
        m.mutated_prompt for m in PromptMutator().generate_mutants(prompt, 20) if m.operator_name == "delete_example"
    ]
    assert deletions == [prefix.strip()]


@given(st.lists(st.integers(1, 6), min_size=1, max_size=40))
def test_sections_stop_at_next_peer_or_ancestor(levels: list[int]) -> None:
    lines = ["#" * level + " Section\n" for level in levels]
    prompt = "".join(lines)
    expected = []
    for i, level in enumerate(levels):
        end = next((j for j in range(i + 1, len(lines)) if levels[j] <= level), len(lines))
        expected.append("".join(lines[i:end]))
    assert [prompt[b.start : b.end] for b in find_blocks(prompt)] == expected
