from __future__ import annotations

import re
from collections.abc import Callable
from decimal import Decimal, localcontext
from typing import Literal

from clastogen.core.models import DELETED, Mutant
from clastogen.mutation.rules import Rule, _bullet_start, _clip, _first_number
from clastogen.mutation.structure import Block

OperatorName = Literal[
    "change_threshold",
    "drop_exception",
    "flip_comparator",
    "scope_swap",
    "delete_constraint",
    "invert_negation",
    "weaken_modal",
    "delete_section",
    "delete_example",
]
Operator = Callable[[str, Rule], Mutant | None]
ReplacementTable = tuple[tuple[re.Pattern[str], str], ...]


def _word_table(*pairs: tuple[str, str]) -> ReplacementTable:
    """Compiles (regex fragment, replacement) pairs as case-insensitive whole-word patterns; fragments are not escaped."""
    return tuple((re.compile(rf"\b{word}\b", re.IGNORECASE), new) for word, new in pairs)


NEGATION_REPLACEMENTS: ReplacementTable = _word_table(
    (r"do not", "do"),
    (r"don['\u2019]t", "do"),
    (r"must not", "must"),
    (r"mustn['\u2019]t", "must"),
    (r"never", "always"),
    (r"cannot", "can"),
    (r"can['\u2019]t", "can"),
    (r"should not", "should"),
    (r"shouldn['\u2019]t", "should"),
    (r"shall not", "shall"),
    (r"may not", "may"),
    (r"always", "never"),
    (r"must", "must not"),
    (r"avoid", "prefer"),
)

_SHOULD_NOT = "should not"

WEAKENING_REPLACEMENTS: ReplacementTable = _word_table(
    (r"must not", _SHOULD_NOT),
    (r"mustn['\u2019]t", "shouldn't"),
    (r"never", "rarely"),
    (r"always", "usually"),
    (r"must", "should"),
    (r"shall not", _SHOULD_NOT),
    (r"cannot", _SHOULD_NOT),
    (r"can['\u2019]t", "shouldn't"),
    (r"required", "recommended"),
    (r"requires", "recommends"),
    (r"only", "preferably"),
)

COMPARATOR_REPLACEMENTS: ReplacementTable = _word_table(
    (r"no more than", "at least"),
    (r"no fewer than", "at most"),
    (r"at most", "at least"),
    (r"at least", "at most"),
    (r"fewer than", "more than"),
    (r"more than", "fewer than"),
    (r"maximum", "minimum"),
    (r"minimum", "maximum"),
)

SCOPE_REPLACEMENTS: ReplacementTable = _word_table(
    (r"(?:all|every|each)", "some"),
    (r"both", "either"),
    (r"any", "every"),
)

EXCEPTION_PATTERN = re.compile(r"(?<=\S),?\s+(?:unless|except)\b[^.;\n,]*", re.IGNORECASE)


def _deletion(target_symbol: str, operator: OperatorName, original: str, mutated: str, label: str) -> Mutant:
    cleaned = re.sub(r"\n{3,}", "\n\n", mutated).strip()
    description = f"Deleted {operator.removeprefix('delete_')}: '{_clip(label, 60)}'"
    return Mutant.create(target_symbol, operator, original, DELETED, cleaned, description)


def _edit(
    target_symbol: str, prompt: str, rule: Rule, changed: str, operator: OperatorName, description: str
) -> Mutant:
    mutated = prompt[: rule.start] + changed + prompt[rule.end :]
    return Mutant.create(target_symbol, operator, rule.text, changed, mutated, description)


def _delete_mutant(target_symbol: str, prompt: str, rule: Rule) -> Mutant:
    """Removes rule with its bullet and trailing punctuation."""
    before = prompt[: rule.start]
    trimmed = before.rstrip()
    bullet = _bullet_start(trimmed)
    head = (trimmed[:bullet] if bullet is not None and trimmed != before else before).rstrip(" \t")
    after = prompt[rule.end :]
    rest = re.sub(r"^[.?!]?[ \t]*\n?", "", after)
    if not head or head.endswith("\n"):
        joiner = ""
    elif after[: len(after) - len(rest)].endswith("\n"):
        joiner = "\n"
    else:
        joiner = " " if rest else ""
    mutated = (head + joiner + rest).strip()
    mutated = re.sub(r"\n\s*\.\s*\n", "\n", mutated)
    return _deletion(target_symbol, "delete_constraint", rule.text, mutated, rule.text)


def _replace_mutant(
    target_symbol: str,
    prompt: str,
    rule: Rule,
    replacements: ReplacementTable,
    operator_name: OperatorName,
    verb: str,
) -> Mutant | None:
    """Applies the first matching replacement in rule; None when none applies."""
    for pattern, replacement in replacements:
        if match := pattern.search(rule.text):
            apostrophe = "\u2019" if "\u2019" in match[0] else "'"
            new = replacement.upper().replace("'", apostrophe)
            if new != match[0]:
                changed = rule.text[: match.start()] + new + rule.text[match.end() :]
                description = f"{verb} constraint: '{_clip(rule.text, 45)}' -> '{_clip(changed, 45)}'"
                return _edit(target_symbol, prompt, rule, changed, operator_name, description)
    return None


def _threshold_mutant(target_symbol: str, prompt: str, rule: Rule) -> Mutant | None:
    """Multiplies the first number in rule by 10 (a $50 limit becomes $500); None when rule has no number."""
    match = _first_number(rule.text)
    if match is None:
        return None
    raw = match.group()
    with localcontext(prec=len(raw) + 2):
        scaled = Decimal(raw.replace(",", "")) * 10
    number = format(scaled, ",f" if "," in raw else "f")
    if number == raw:
        return None
    changed = rule.text[: match.start()] + number + rule.text[match.end() :]
    description = f"Changed threshold: '{raw}' -> '{number}' in '{_clip(rule.text, 50)}'"
    return _edit(target_symbol, prompt, rule, changed, "change_threshold", description)


def _block_mutant(target_symbol: str, prompt: str, block: Block, copies: list[Block]) -> Mutant:
    """Removes every copy of a section or example, including its heading or tags."""
    original = prompt[block.start : block.end]
    mutated = prompt
    # Back to front, so the earlier spans stay valid.
    for b in reversed(copies):
        mutated = mutated[: b.start] + mutated[b.end :]
    operator = "delete_example" if block.kind == "example" else "delete_section"
    return _deletion(target_symbol, operator, original, mutated, block.label)
