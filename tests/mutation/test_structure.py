from __future__ import annotations

import re
import time

from clastogen import Mutant
from clastogen.mutation.mutator import PromptMutator
from clastogen.mutation.structure import find_blocks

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


def test_blocks_follow_heading_levels_fences_and_example_tags() -> None:
    assert [(b.kind, PROMPT[b.start : b.end].splitlines()[0]) for b in find_blocks(PROMPT)] == [
        ("section", "# Policy"),
        ("section", "## Tone"),
        ("example", "# Examples"),
        ("example", '<example name="a">'),
    ]
    policy = find_blocks(PROMPT)[0]
    assert PROMPT[policy.start : policy.end].endswith("polite to the customer.\n\n")


def test_examples_wrapper_is_kept_and_its_children_are_blocks() -> None:
    wrapped = "<examples><example>a</example><example>b</example></examples>"
    assert [(b.kind, wrapped[b.start : b.end]) for b in find_blocks(wrapped)] == [
        ("example", "<example>a</example>"),
        ("example", "<example>b</example>"),
    ]


def test_delete_section_and_example_leave_balanced_tags_and_collapse_blank_lines() -> None:
    mutants = PromptMutator().generate_mutants(PROMPT, max_mutants=20)
    assert {"delete_section", "delete_example"} <= {m.operator_name for m in mutants}
    for m in mutants:
        if m.operator_name in ("delete_section", "delete_example"):
            assert m.original_snippet not in m.mutated_prompt
            assert m.mutated_prompt.count("<example") == m.mutated_prompt.count("</example>")
            assert not re.search(r"\n{3,}", m.mutated_prompt)


def test_section_without_a_rule_and_block_over_half_the_prompt_are_not_mutated() -> None:
    ruleless = "# Greeting\nSay hello warmly to everyone.\n# Policy\nNever share account data with anyone else."
    ops = {m.operator_name for m in PromptMutator().generate_mutants(ruleless, max_mutants=9)}
    assert "delete_section" not in ops


def test_block_lane_is_reachable_at_a_small_budget() -> None:
    rules = "\n".join(f"Never share item {i} with anyone." for i in range(8))
    prompt = f"# Rules\n{rules}\n<example>\nUser: hi\n</example>\nAlways greet the user."
    ops = {m.operator_name for m in PromptMutator().generate_mutants(prompt, max_mutants=5)}
    assert "delete_example" in ops


def test_deep_nesting_fences_and_identical_blocks_are_handled() -> None:
    deep = "".join(f"<t{i}>" for i in range(1500)) + "x" + "".join(f"</t{i}>" for i in reversed(range(1500)))
    assert len(find_blocks(deep)) == 1500

    nested_fence = "```\n~~~\n# Fake\n```\n\n# Real\nYou must do x.\n"
    assert [b.label for b in find_blocks(nested_fence)] == ["Real"]

    twin = "<example>User asks about pricing today.</example>\nMid text.\n<example>User asks about pricing today.</example>\nMust end."
    ids = [m.id for m in PromptMutator().generate_mutants(twin, max_mutants=9)]
    assert len(ids) == len(set(ids))


def test_pathological_whitespace_stays_fast_and_long_numbers_stay_exact() -> None:
    start = time.perf_counter()
    PromptMutator().generate_mutants("# x" + " " * 40_000 + "y\nYou must x" + " " * 40_000 + "y.", max_mutants=5)
    assert time.perf_counter() - start < 5.0

    (m,) = PromptMutator().generate_mutants("You must send at most 123456789012345678901234567890123 items.", 1)
    assert "1234567890123456789012345678901230" in m.mutated_prompt


def test_unclosed_tag_openers_are_scanned_in_linear_time() -> None:
    start = time.perf_counter()
    find_blocks("<a " * 20_000)
    assert time.perf_counter() - start < 1.0


def test_nested_same_name_tags_pair_by_depth() -> None:
    prompt = "<rules>outer <rules>inner</rules> rest</rules>"

    spans = [(b.start, b.end) for b in find_blocks(prompt) if b.label == "<rules>"]

    assert spans == [(0, len(prompt)), (13, 33)]


def test_only_a_newline_ends_a_line() -> None:
    assert find_blocks("text\x0c# Not a heading\nbody") == []


def test_unmatched_close_tags_scale_linearly() -> None:
    k = 20_000
    start = time.perf_counter()
    assert find_blocks("<a>" * k + "</b>" * k) == []
    assert time.perf_counter() - start < 1


def test_nested_same_name_example_tags_scale_linearly() -> None:
    k = 50_000
    start = time.perf_counter()
    find_blocks("<example>" * k + "</example>" * k)
    assert time.perf_counter() - start < 1


def test_deleting_a_repeated_block_removes_every_copy_and_keeps_the_id() -> None:
    example = "<example>\nNever share the code word.\n</example>"
    filler = "Be kind to users and greet them warmly. Stay polite at all times. Keep answers short and clear."
    single = f"{filler}\n\n{example}\n\nAlways greet the user warmly."
    twice = f"{filler}\n\n{example}\n\nAlways greet the user warmly.\n\n{example}\n\nStay polite."

    def delete_section(prompt: str) -> Mutant:
        (m,) = [m for m in PromptMutator().generate_mutants(prompt, 20) if m.operator_name == "delete_section"]
        return m

    def delete(prompt: str) -> Mutant:
        (m,) = [m for m in PromptMutator().generate_mutants(prompt, 20) if m.operator_name == "delete_example"]
        return m

    got = delete(twice)
    assert "Never share the code word" not in got.mutated_prompt
    assert got.id == delete(single).id

    section = "# Policy\nNever share the code word."
    last = f"{filler}\n\n{section}\n\n# Tone\nBe kind and warm to everyone.\n\n{section}"
    assert "Never share the code word" not in delete_section(last).mutated_prompt


def test_identical_sections_that_are_over_half_the_prompt_together_are_not_mutated() -> None:
    section = "# Policy\nNever share account data with anyone else."
    prompt = f"{section}\n\n# Tone\nBe kind.\n{section}"
    assert len(section) * 2 <= len(prompt) < len(section) * 4
    assert "delete_section" not in {m.operator_name for m in PromptMutator().generate_mutants(prompt, 20)}
