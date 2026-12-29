from __future__ import annotations

import dataclasses
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Sequence
from functools import partial

from clastogen.core.models import CUSTOM_OPERATOR, CustomMutant, Mutant
from clastogen.mutation.operators import (
    COMPARATOR_REPLACEMENTS,
    EXCEPTION_PATTERN,
    NEGATION_REPLACEMENTS,
    SCOPE_REPLACEMENTS,
    WEAKENING_REPLACEMENTS,
    Operator,
    OperatorName,
    ReplacementTable,
    _block_mutant,
    _delete_mutant,
    _replace_mutant,
    _threshold_mutant,
)
from clastogen.mutation.rules import Rule, _bare, _holding, _rule_spans, _rule_texts, _sentences
from clastogen.mutation.structure import Block, find_blocks


class PromptMutator:
    """Extracts load-bearing imperative constraints and generates targeted prompt mutants."""

    def __init__(self, target_symbol: str = "SYSTEM_PROMPT", custom: Sequence[CustomMutant] = ()) -> None:
        self.target_symbol = target_symbol
        self.custom = [c for c in custom if c.target == target_symbol]

    def extract_candidate_rules(self, prompt: str) -> list[str]:
        """Return candidate rules and sentences covered by custom mutants."""
        return list(_rule_texts(prompt, self.custom, matched=True).values())

    def extract_unmatched_sentences(self, prompt: str) -> list[str]:
        """Return sentences skipped by rule discovery, excluding examples."""
        return list(_rule_texts(prompt, self.custom, matched=False).values())

    def _eligible_blocks(self, prompt: str, rules: Sequence[Rule]) -> dict[Block, list[Block]]:
        """Group copies once. Together they may cover at most half the prompt."""
        groups: dict[str, list[Block]] = defaultdict(list)
        for block in find_blocks(prompt):
            groups[prompt[block.start : block.end].rstrip()].append(block)
        starts = [r.start for r in rules]
        eligible: dict[Block, list[Block]] = {}
        for copies in groups.values():
            for block in copies:
                if (block.end - block.start) * len(copies) * 2 > len(prompt):
                    continue
                index = bisect_left(starts, block.start)
                if block.kind == "example" or (index < len(rules) and rules[index].end <= block.end):
                    eligible[block] = copies
                    break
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
        candidates = _rule_texts(prompt, self.custom, matched=True)
        sentences = _sentences(prompt) if self.custom else []
        credited: list[Mutant] = []
        for m in unique.values():
            held = m.original_snippet
            if m.operator_name == CUSTOM_OPERATOR:
                held = _holding(prompt, held, sentences) or ""
            credit = candidates.get(_bare(held))
            credited.append(dataclasses.replace(m, rules=(credit,) if credit is not None else ()))
        return credited

    def _every_copy(self, op: Operator, prompt: str, rule: Rule, copies: int) -> Mutant | None:
        """Applies op to rule, then to each later sentence with the same text, so no copy keeps the rule intact."""
        if (mutant := op(prompt, rule)) is None:
            return None
        for _ in range(copies - 1):
            same = next((s for s in _sentences(mutant.mutated_prompt) if _bare(s.text) == _bare(rule.text)), None)
            if same is None or (again := op(mutant.mutated_prompt, same)) is None:
                break
            mutant = dataclasses.replace(mutant, mutated_prompt=again.mutated_prompt)
        return mutant

    def _builtin_mutants(self, prompt: str, max_mutants: int) -> Sequence[Mutant]:
        """Generates a bounded sequence of mutants (deletions, negation inversions, modal weakenings, threshold changes, dropped exceptions, flipped comparators, narrowed scopes, deleted sections and examples)."""

        spans = _rule_spans(prompt)
        unique: dict[str, Rule] = {}
        for rule in spans:
            unique.setdefault(_bare(rule.text), rule)
        candidates = list(unique.values())
        copies = Counter(_bare(rule.text) for rule in spans)
        blocks = self._eligible_blocks(prompt, candidates)
        lanes: list[Rule | Block] = sorted([*candidates, *blocks], key=lambda lane: lane.start)
        if len(lanes) > max_mutants:
            step = len(lanes) / max_mutants
            lanes = [lanes[int(i * step)] for i in range(max_mutants)]

        def replace(table: ReplacementTable, operator_name: OperatorName, verb: str) -> Operator:
            return partial(
                _replace_mutant,
                self.target_symbol,
                replacements=table,
                operator_name=operator_name,
                verb=verb,
            )

        specific = (
            partial(_threshold_mutant, self.target_symbol),
            replace(((EXCEPTION_PATTERN, ""),), "drop_exception", "Dropped"),
            replace(COMPARATOR_REPLACEMENTS, "flip_comparator", "Flipped"),
            replace(SCOPE_REPLACEMENTS, "scope_swap", "Narrowed"),
        )
        rotating = (
            partial(_delete_mutant, self.target_symbol),
            replace(NEGATION_REPLACEMENTS, "invert_negation", "Inverted"),
            replace(WEAKENING_REPLACEMENTS, "weaken_modal", "Weakened"),
        )

        def mutations(i: int, lane: Rule | Block) -> Iterator[Mutant]:
            if isinstance(lane, Block):
                yield _block_mutant(self.target_symbol, prompt, lane, blocks[lane])
                return
            offset = i % len(rotating)
            for op in (*specific, *rotating[offset:], *rotating[:offset]):
                if mutant := self._every_copy(op, prompt, lane, copies[_bare(lane.text)]):
                    yield mutant

        # Take one edit per turn. Retire exhausted lanes and stop exactly at the cap.
        active = deque(mutations(i, lane) for i, lane in enumerate(lanes))
        selected: list[Mutant] = []
        while active and len(selected) < max_mutants:
            edits = active.popleft()
            if (edit := next(edits, None)) is not None:
                selected.append(edit)
                active.append(edits)
        return selected
