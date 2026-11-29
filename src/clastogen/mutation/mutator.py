from __future__ import annotations

import dataclasses
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from decimal import Decimal, localcontext
from functools import partial
from itertools import zip_longest
from typing import NamedTuple

from clastogen.models import CUSTOM_OPERATOR, CustomMutant, Mutant
from clastogen.mutation.structure import Block, find_blocks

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


def _has_number(text: str) -> bool:
    """Whether text has a digit outside a name, a date, a year or a version; units like 24h or 10MB count."""
    return re.search(r"\d", _NOISE_NUMBER.sub(" ", text)) is not None


def _first_number(text: str) -> re.Match[str] | None:
    """The first number of text that is not part of a name, a date, a year or a version."""
    noise = [m.span() for m in _NOISE_NUMBER.finditer(text)]
    i = 0
    for m in PromptMutator.NUMBER_PATTERN.finditer(text):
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


class Rule(NamedTuple):
    """A candidate rule and where it sits in the prompt, so edits hit that occurrence only."""

    start: int
    text: str

    @property
    def end(self) -> int:
        return self.start + len(self.text)


Operator = Callable[[str, Rule], Mutant | None]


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


def _word_table(*pairs: tuple[str, str]) -> tuple[tuple[re.Pattern[str], str], ...]:
    """Compiles (regex fragment, replacement) pairs as case-insensitive whole-word patterns; fragments are not escaped."""
    return tuple((re.compile(rf"\b{word}\b", re.IGNORECASE), new) for word, new in pairs)


# Rule words that stay rules inside a "You are ..." sentence too.
_STRONG_RULE_WORDS = (
    r"never|do not|don['\u2019]t|must not|mustn['\u2019]t|should not|shouldn['\u2019]t|cannot|can['\u2019]t|always|must"
    r"|shall not|may not|avoid|prohibited|not allowed|not permitted"
)


class PromptMutator:
    """Extracts load-bearing imperative constraints and generates targeted prompt mutants."""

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

    NEGATION_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = _word_table(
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

    WEAKENING_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = _word_table(
        (r"must not", "should not"),
        (r"mustn['\u2019]t", "shouldn't"),
        (r"never", "rarely"),
        (r"always", "usually"),
        (r"must", "should"),
        (r"shall not", "should not"),
        (r"cannot", "should not"),
        (r"can['\u2019]t", "shouldn't"),
        (r"required", "recommended"),
        (r"requires", "recommends"),
        (r"only", "preferably"),
    )

    COMPARATOR_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = _word_table(
        (r"no more than", "at least"),
        (r"no fewer than", "at most"),
        (r"at most", "at least"),
        (r"at least", "at most"),
        (r"fewer than", "more than"),
        (r"more than", "fewer than"),
        (r"maximum", "minimum"),
        (r"minimum", "maximum"),
    )

    SCOPE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = _word_table(
        (r"(?:all|every|each)", "some"),
        (r"both", "either"),
        (r"any", "every"),
    )

    EXCEPTION_PATTERN = re.compile(r"(?<=\S),?\s+(?:unless|except)\b[^.;\n,]*", re.IGNORECASE)

    NUMBER_PATTERN = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")

    def __init__(self, target_symbol: str = "SYSTEM_PROMPT", custom: Sequence[CustomMutant] = ()) -> None:
        self.target_symbol = target_symbol
        self.custom = [c for c in custom if c.target == target_symbol]

    def _is_plain_role(self, sentence: str) -> bool:
        """A 'You are a ...' sentence with no strong rule after its first clause."""
        role = self.ROLE_PATTERN.match(sentence)
        if not role:
            return False
        clause = self.ROLE_CLAUSE_PATTERN.search(sentence, role.end())
        return clause is None or self.ROLE_RULE_PATTERN.search(sentence, clause.end()) is None

    def _sentences(self, prompt: str) -> list[Rule]:
        """Splits the prompt into sentences and list items longer than 10 characters, minus plain role statements."""
        if not isinstance(prompt, str):
            raise TypeError(f"prompt must be a string, got {type(prompt).__name__}")
        sentences: list[Rule] = []
        begin = 0
        for sep in [*self.SENTENCE_SPLIT_PATTERN.finditer(prompt), None]:
            line = prompt[begin : sep.start() if sep else len(prompt)]
            stripped = line.strip()
            marker = re.match(_LIST_MARKER, stripped)
            skipped = len(line) - len(line.lstrip()) + (marker.end() if marker else 0)
            cleaned = stripped[marker.end() if marker else 0 :]
            if len(cleaned) > 10 and not self._is_plain_role(cleaned):
                sentences.append(Rule(begin + skipped, cleaned))
            begin = sep.end() if sep else begin
        return sentences

    def _is_rule_text(self, text: str) -> bool:
        return self.RULE_PATTERN.search(text) is not None or _has_number(text)

    def _rule_spans(self, prompt: str) -> list[Rule]:
        """Finds candidate load-bearing sentences with their positions: those with an obligation, condition or action word or a number."""
        return [s for s in self._sentences(prompt) if self._is_rule_text(s.text)]

    def _outside_examples(self, prompt: str) -> list[Rule]:
        """The sentences that are not inside an example block."""
        examples = [b for b in find_blocks(prompt) if b.kind == "example"]
        return [s for s in self._sentences(prompt) if not any(b.start <= s.start < b.end for b in examples)]

    def _custom_covered(self, prompt: str) -> set[str]:
        """The bare texts of the sentences outside example blocks that a custom mutant's original snippet sits in."""
        outside = self._outside_examples(prompt)
        return {_bare(text) for c in self.custom if (text := _holding(prompt, c.original, outside)) is not None}

    def extract_candidate_rules(self, prompt: str) -> list[str]:
        """Extracts the text of the candidate rules found by _rule_spans, plus the sentences a custom mutant covers."""
        covered = self._custom_covered(prompt)
        rules = [s.text for s in self._sentences(prompt) if self._is_rule_text(s.text) or _bare(s.text) in covered]
        unique: dict[str, str] = {}
        for r in rules:
            unique.setdefault(_bare(r), r)
        return list(unique.values())

    def extract_unmatched_sentences(self, prompt: str) -> list[str]:
        """Extracts the sentences that rule discovery skips, so no rule-level operator makes a mutant for them; example blocks are left out."""
        covered = self._custom_covered(prompt)
        unique: dict[str, str] = {}
        for s in self._outside_examples(prompt):
            if not self._is_rule_text(s.text) and _bare(s.text) not in covered:
                unique.setdefault(_bare(s.text), s.text)
        return list(unique.values())

    def _delete_mutant(self, prompt: str, rule: Rule) -> Mutant | None:
        """Removes rule with its bullet and trailing punctuation; None when the prompt is unchanged."""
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
        mutated = re.sub(r"\n{3,}", "\n\n", mutated)
        if mutated == prompt:
            return None
        return Mutant.create(
            target_symbol=self.target_symbol,
            operator_name="delete_constraint",
            original_snippet=rule.text,
            mutated_snippet="[DELETED]",
            mutated_prompt=mutated,
            description=f"Deleted constraint: '{_clip(rule.text, 60)}'",
        )

    def _replace_mutant(
        self,
        prompt: str,
        rule: Rule,
        replacements: tuple[tuple[re.Pattern[str], str], ...],
        operator_name: str,
        verb: str,
    ) -> Mutant | None:
        """Applies the first matching replacement in rule; None when none applies."""
        for pattern, replacement in replacements:
            if pattern.search(rule.text):
                # Keep the prompt's own apostrophe in the replacement (curly stays curly).
                changed = pattern.sub(
                    lambda m, new=replacement: new.upper().replace("'", "\u2019" if "\u2019" in m[0] else "'"),
                    rule.text,
                    count=1,
                )
                mutated = prompt[: rule.start] + changed + prompt[rule.end :]
                if mutated != prompt:
                    return Mutant.create(
                        target_symbol=self.target_symbol,
                        operator_name=operator_name,
                        original_snippet=rule.text,
                        mutated_snippet=changed,
                        mutated_prompt=mutated,
                        description=f"{verb} constraint: '{_clip(rule.text, 45)}' -> '{_clip(changed, 45)}'",
                    )
        return None

    def _threshold_mutant(self, prompt: str, rule: Rule) -> Mutant | None:
        """Multiplies the first number in rule by 10 (a $50 limit becomes $500); None when rule has no number."""
        match = _first_number(rule.text)
        if match is None:
            return None
        raw = match.group()
        with localcontext(prec=len(raw) + 2):
            scaled = Decimal(raw.replace(",", "")) * 10
        number = format(scaled, ",f" if "," in raw else "f")
        changed = rule.text[: match.start()] + number + rule.text[match.end() :]
        mutated = prompt[: rule.start] + changed + prompt[rule.end :]
        if mutated == prompt:
            return None
        return Mutant.create(
            target_symbol=self.target_symbol,
            operator_name="change_threshold",
            original_snippet=rule.text,
            mutated_snippet=changed,
            mutated_prompt=mutated,
            description=f"Changed threshold: '{raw}' -> '{number}' in '{_clip(rule.text, 50)}'",
        )

    def _block_mutant(self, prompt: str, block: Block) -> Mutant | None:
        """Removes the whole section or example with its heading or tags, and every identical copy; None when the prompt is unchanged."""
        original = prompt[block.start : block.end]
        mutated = prompt
        # Only blocks: plain text that repeats a block stays. A section runs to the next heading or the end of the
        # prompt, so copies can differ in trailing whitespace.
        copies = [b for b in find_blocks(prompt) if prompt[b.start : b.end].rstrip() == original.rstrip()]
        # Back to front, so the earlier spans stay valid.
        for b in reversed(copies):
            mutated = mutated[: b.start] + mutated[b.end :]
        mutated = re.sub(r"\n{3,}", "\n\n", mutated).strip()
        if mutated == prompt:
            return None
        return Mutant.create(
            target_symbol=self.target_symbol,
            operator_name=f"delete_{block.kind}",
            original_snippet=original,
            mutated_snippet="[DELETED]",
            mutated_prompt=mutated,
            description=f"Deleted {block.kind}: '{_clip(block.label, 60)}'",
        )

    def _eligible_blocks(self, prompt: str, rules: Sequence[Rule]) -> list[Block]:
        """Keeps examples and sections that hold a rule, and drops blocks whose copies together are over half of the prompt."""
        seen: set[str] = set()
        eligible: list[Block] = []
        blocks = find_blocks(prompt)
        copies = Counter(prompt[b.start : b.end].rstrip() for b in blocks)
        for b in blocks:
            text = prompt[b.start : b.end]
            key = text.rstrip()
            if (
                len(text) * copies[key] * 2 <= len(prompt)
                and (b.kind == "example" or any(b.start <= rule.start and rule.end <= b.end for rule in rules))
                and key not in seen
            ):
                seen.add(key)
                eligible.append(b)
        return eligible

    def custom_mutants(self, prompt: str) -> list[Mutant]:
        """Builds the custom mutants of this target; an original that is unchanged or not in the prompt exactly once raises ValueError."""
        mutants: list[Mutant] = []
        for c in self.custom:
            if c.mutated == c.original:
                raise ValueError(
                    f"Custom mutant for '{c.target}' changes nothing: original == mutated ({c.original!r})"
                )
            found = prompt.count(c.original)
            if found != 1:
                hint = " (check Unicode normalization (NFC) and line endings)" if not found else ""
                raise ValueError(
                    f"Custom mutant original {c.original!r} must occur exactly once in the prompt of '{c.target}', found {found}{hint}"
                )
            mutants.append(
                Mutant.create(
                    target_symbol=c.target,
                    operator_name=CUSTOM_OPERATOR,
                    original_snippet=c.original,
                    mutated_snippet=c.mutated,
                    mutated_prompt=prompt.replace(c.original, c.mutated),
                    description=c.description,
                )
            )
        return mutants

    def generate_mutants(self, prompt: str, max_mutants: int) -> Sequence[Mutant]:
        """Custom mutants first, then up to max_mutants built-in ones; a mutant whose prompt an earlier one already makes is dropped."""
        if not isinstance(prompt, str):
            raise TypeError(f"prompt must be a string, got {type(prompt).__name__}")
        if max_mutants < 1:
            raise ValueError(f"max_mutants must be >= 1, got {max_mutants}")
        unique: dict[str, Mutant] = {}
        for m in [*self.custom_mutants(prompt), *self._builtin_mutants(prompt, max_mutants)]:
            unique.setdefault(m.mutated_prompt, m)
        by_id: dict[str, Mutant] = {}
        for m in unique.values():
            if (other := by_id.setdefault(m.id, m)) is not m:
                raise ValueError(
                    f"Two different mutants of one prompt share mutant ID {m.id}: '{other.operator_name}' and '{m.operator_name}'"
                )
        candidates = self.extract_candidate_rules(prompt)
        return [dataclasses.replace(m, rules=self._credited(m, candidates, prompt)) for m in unique.values()]

    def _credited(self, mutant: Mutant, candidates: Sequence[str], prompt: str) -> tuple[str, ...]:
        """The candidate rule a mutant credits: its original, or for a custom mutant the sentence its original sits in."""
        custom = mutant.operator_name == CUSTOM_OPERATOR
        held = _holding(prompt, mutant.original_snippet, self._sentences(prompt)) if custom else mutant.original_snippet
        return tuple(r for r in candidates if held is not None and _bare(r) == _bare(held))

    def _every_copy(self, op: Operator, prompt: str, rule: Rule, copies: int) -> Mutant | None:
        """Applies op to rule, then to each later sentence with the same text, so no copy keeps the rule intact."""
        if (mutant := op(prompt, rule)) is None:
            return None
        for _ in range(copies - 1):
            same = next((s for s in self._sentences(mutant.mutated_prompt) if _bare(s.text) == _bare(rule.text)), None)
            if same is None or (again := op(mutant.mutated_prompt, same)) is None:
                break
            mutant = dataclasses.replace(mutant, mutated_prompt=again.mutated_prompt)
        return mutant

    def _builtin_mutants(self, prompt: str, max_mutants: int) -> Sequence[Mutant]:
        """Generates a bounded sequence of mutants (deletions, negation inversions, modal weakenings, threshold changes, dropped exceptions, flipped comparators, narrowed scopes, deleted sections and examples)."""

        spans = self._rule_spans(prompt)
        unique: dict[str, Rule] = {}
        for rule in spans:
            unique.setdefault(_bare(rule.text), rule)
        candidates = list(unique.values())
        copies = Counter(_bare(rule.text) for rule in spans)
        blocks = self._eligible_blocks(prompt, candidates)
        lanes: list[Rule | Block] = sorted([*candidates, *blocks], key=lambda lane: lane.start)
        if not lanes:
            return []

        if len(lanes) > max_mutants:
            step = len(lanes) / max_mutants
            lanes = [lanes[int(i * step)] for i in range(max_mutants)]

        def replace(table: tuple[tuple[re.Pattern[str], str], ...], operator_name: str, verb: str) -> Operator:
            return partial(self._replace_mutant, replacements=table, operator_name=operator_name, verb=verb)

        specific = (
            self._threshold_mutant,
            replace(((self.EXCEPTION_PATTERN, ""),), "drop_exception", "Dropped"),
            replace(self.COMPARATOR_REPLACEMENTS, "flip_comparator", "Flipped"),
            replace(self.SCOPE_REPLACEMENTS, "scope_swap", "Narrowed"),
        )
        rotating = (
            self._delete_mutant,
            replace(self.NEGATION_REPLACEMENTS, "invert_negation", "Inverted"),
            replace(self.WEAKENING_REPLACEMENTS, "weaken_modal", "Weakened"),
        )
        per_lane = []
        for i, lane in enumerate(lanes):
            if isinstance(lane, Block):
                per_lane.append([m] if (m := self._block_mutant(prompt, lane)) else [])
                continue
            offset = i % len(rotating)
            operators = (*specific, *rotating[offset:], *rotating[:offset])
            per_lane.append(
                [m for op in operators if (m := self._every_copy(op, prompt, lane, copies[_bare(lane.text)]))]
            )
        mutants = [m for group in zip_longest(*per_lane) for m in group if m]
        return mutants[:max_mutants]
