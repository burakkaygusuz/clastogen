from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from clastogen.core.models import CustomMutant
from clastogen.mutation.structure import find_blocks

_LIST_MARKER = r"(?:[-*]|\d+[.)])\s+"

_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_UNITS = (
    r"words?|characters?|chars?|tokens?|lines?|items?|steps?|times?|requests?|usd|eur|dollars?|euros?"
    r"|bullets?|sentences?|paragraphs?|pages?"
)
# A number that names something rather than limits it: a model or product name (GPT-4), an ISO date, a version or a
# year. A name does not start with a quantity word (top-5, max-5). A year is read only in year context (after a
# preposition or a month, or before a date separator) and not before a unit (in 2000 words).
_NOISE_NUMBER = re.compile(
    r"\b(?!(?i:top|bottom|under|over|first|last|next|to|max|min)-)[A-Za-z]+-\d+(?:\.\d+)?[A-Za-z]*\b"
    r"|\b(?:19|20)\d{2}(?:[/-]\d{1,2}){1,2}\b"
    rf"|\b(?i:(?:in|since|until|by|from|before|after|(?:{_MONTHS}))\s+)(?:19|20)\d{{2}}"
    rf"(?![%\d]|[.,/-]\d|\s+(?i:{_UNITS})\b)"
    r"|\b(?<![\d.])(?!\d{1,3}(?:\.\d{3})+(?!\.?\d)\b)v?\d+(?:\.\d+){2,}\b|\bv\d+(?:\.\d+)?\b",
)

# Rule words that stay rules inside a "You are ..." sentence too.
_STRONG_RULE_WORDS = (
    r"never|do not|don['\u2019]t|must not|mustn['\u2019]t|should not|shouldn['\u2019]t|cannot|can['\u2019]t|always|must"
    r"|shall not|may not|avoid|prohibited|not allowed|not permitted"
)

RULE_PATTERN = re.compile(
    rf"\b(?:{_STRONG_RULE_WORDS}|only|requires?|required"
    r"|if|unless|except|at most|at least|no more than|no fewer than|fewer than|within|without"
    r"|escalate|refuse|reject|decline|approve)\b",
    re.IGNORECASE,
)

ROLE_PATTERN = re.compile(r"you are (?:an?|the)\b", re.IGNORECASE)

# A role sentence is a rule only when one of these follows its first clause ("an agent who must never ...").
ROLE_CLAUSE_PATTERN = re.compile(r"\b(?:who|that|which|and)\b|[,;]", re.IGNORECASE)
ROLE_RULE_PATTERN = re.compile(
    rf"\b(?:{_STRONG_RULE_WORDS}|only (?:respond|answer|reply|output|return|use|include|mention))\b",
    re.IGNORECASE,
)

SENTENCE_SPLIT_PATTERN = re.compile(r"\n+|(?<!\be\.g)(?<!\bi\.e)(?<!\betc)[.?!]\s+")

NUMBER_PATTERN = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")


class Rule(NamedTuple):
    """A candidate rule and where it sits in the prompt, so edits hit that occurrence only."""

    start: int
    text: str

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def _has_number(text: str) -> bool:
    """Whether text has a digit outside a name, a date, a year or a version; units like 24h or 10MB count."""
    return re.search(r"\d", _NOISE_NUMBER.sub(" ", text)) is not None


def _first_number(text: str) -> re.Match[str] | None:
    """The first number of text that is not part of a name, a date, a year or a version."""
    noise = [m.span() for m in _NOISE_NUMBER.finditer(text)]
    i = 0
    for m in NUMBER_PATTERN.finditer(text):
        # Both lists are sorted, so one forward pass finds the noise span that could hold this number.
        while i < len(noise) and noise[i][1] <= m.start():
            i += 1
        if i == len(noise) or m.start() < noise[i][0]:
            return m
    return None


def _holding(prompt: str, original: str, sentences: Iterable[Rule]) -> str | None:
    """The sentence where a custom mutant's original snippet occurs in prompt, or None.

    Sentences are stored without their trailing punctuation, so an original copied with its period must still match.
    The position decides, so a sentence that only repeats the snippet's words elsewhere is not held.
    """
    found = prompt.find(original)
    core = original.strip().rstrip(".!?;:").rstrip()
    if found < 0 or not core:
        return None
    start = found + len(original) - len(original.lstrip())
    return next((s.text for s in sentences if s.start <= start and start + len(core) <= s.end), None)


def _bare(text: str) -> str:
    """A sentence without its end punctuation, which only the last sentence of a prompt keeps, so its copies compare equal."""
    return text.rstrip(".?!")


def _clip(text: str, limit: int) -> str:
    """Shortens text to at most limit characters at a word boundary and marks the cut with an ellipsis."""
    text = text.strip()
    if len(text) <= limit:
        return text
    head = text[:limit] if text[limit].isspace() else text[:limit].rsplit(maxsplit=1)[0]
    return head.rstrip(" ,.;:") + "…"


def _bullet_start(text: str) -> int | None:
    """Returns where a list marker (-, *, 1. or 1)) ending text starts its line, or None; no regex, so it stays linear."""
    if text.endswith(("-", "*")):
        start = len(text) - 1
    else:
        digits = text[:-1].rstrip("0123456789")
        if not text.endswith((".", ")")) or len(digits) == len(text) - 1:
            return None
        start = len(digits)
    head = text[:start].rstrip(" \t")
    return start if not head or head.endswith("\n") else None


def _is_plain_role(sentence: str) -> bool:
    """A 'You are a ...' sentence with no strong rule after its first clause."""
    role = ROLE_PATTERN.match(sentence)
    if not role:
        return False
    clause = ROLE_CLAUSE_PATTERN.search(sentence, role.end())
    return clause is None or ROLE_RULE_PATTERN.search(sentence, clause.end()) is None


def _sentences(prompt: str) -> list[Rule]:
    """Splits the prompt into sentences and list items longer than 10 characters, minus plain role statements."""
    if not isinstance(prompt, str):
        raise TypeError(f"prompt must be a string, got {type(prompt).__name__}")
    sentences: list[Rule] = []
    begin = 0
    for sep in [*SENTENCE_SPLIT_PATTERN.finditer(prompt), None]:
        line = prompt[begin : sep.start() if sep else len(prompt)]
        stripped = line.strip()
        marker = re.match(_LIST_MARKER, stripped)
        skipped = len(line) - len(line.lstrip()) + (marker.end() if marker else 0)
        cleaned = stripped[marker.end() if marker else 0 :]
        if len(cleaned) > 10 and not _is_plain_role(cleaned):
            sentences.append(Rule(begin + skipped, cleaned))
        begin = sep.end() if sep else begin
    return sentences


def _is_rule_text(text: str) -> bool:
    return RULE_PATTERN.search(text) is not None or _has_number(text)


def _rule_spans(prompt: str) -> list[Rule]:
    """Finds candidate load-bearing sentences with their positions: those with an obligation, condition or action word or a number."""
    return [s for s in _sentences(prompt) if _is_rule_text(s.text)]


def _outside_examples(prompt: str) -> list[Rule]:
    """The sentences that are not inside an example block."""
    examples = (b for b in find_blocks(prompt) if b.kind == "example")
    block = next(examples, None)
    covered_until = 0
    outside: list[Rule] = []
    for sentence in _sentences(prompt):
        while block and block.start <= sentence.start:
            covered_until = max(covered_until, block.end)
            block = next(examples, None)
        if sentence.start >= covered_until:
            outside.append(sentence)
    return outside


def _rule_texts(prompt: str, custom: Sequence[CustomMutant], *, matched: bool) -> dict[str, str]:
    outside = _outside_examples(prompt) if custom or not matched else []
    covered = {_bare(t) for c in custom if (t := _holding(prompt, c.original, outside)) is not None}
    unique: dict[str, str] = {}
    for sentence in _sentences(prompt) if matched else outside:
        key = _bare(sentence.text)
        if (key in covered or _is_rule_text(sentence.text)) == matched:
            unique.setdefault(key, sentence.text)
    return unique
