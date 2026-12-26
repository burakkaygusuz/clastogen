from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

_HEADING = re.compile(r"^(#{1,6})[ \t]+(\S.*)$")
_XML_TAG = re.compile(r"<([A-Za-z][\w-]*)(?:\s[^<>]*)?>|</([A-Za-z][\w-]*)>")
_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})([^\n]*)")
_LINE = re.compile(r"[^\n]+\n?|\n")
_EXAMPLE = re.compile(r"\bexamples?\b", re.IGNORECASE)


@dataclass(frozen=True)
class Block:
    """A span prompt[start:end] that deleting leaves the rest of the prompt well formed."""

    kind: Literal["section", "example"]
    start: int
    end: int
    label: str


def _is_example_tag(name: str) -> bool:
    return name.lower() in ("example", "examples")


def _scan_markdown(prompt: str) -> tuple[list[tuple[int, int, str]], list[tuple[int, int]]]:
    """Scans Markdown lines once to collect (level, start, title) headings and (start, end) fenced code spans."""
    headings: list[tuple[int, int, str]] = []
    fenced_spans: list[tuple[int, int]] = []
    fence = ""
    fence_start = 0
    for line in _LINE.finditer(prompt):
        text = line[0]
        marker = _FENCE.match(text)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fenced_spans.append((fence_start, line.end()))
                fence = ""
            continue
        if marker and (marker[1][0] == "~" or "`" not in marker[2]):
            fence = marker[1]
            fence_start = line.start()
        elif heading := _HEADING.match(text.rstrip()):
            headings.append((len(heading[1]), line.start(), heading[2]))
    if fence:
        fenced_spans.append((fence_start, len(prompt)))
    return headings, fenced_spans


def _xml_blocks(prompt: str, fenced_spans: list[tuple[int, int]]) -> list[Block]:
    """Pairs XML tags with a stack, skipping tags inside fenced code blocks."""
    blocks: list[Block] = []
    open_tags: list[tuple[str, int]] = []
    has_example: list[bool] = []
    stack_index: dict[str, list[int]] = {}
    span_idx = 0
    for m in _XML_TAG.finditer(prompt):
        while span_idx < len(fenced_spans) and fenced_spans[span_idx][1] <= m.start():
            span_idx += 1
        if span_idx < len(fenced_spans) and fenced_spans[span_idx][0] <= m.start():
            continue
        if m[1]:
            if m[0].endswith("/>"):
                continue
            stack_index.setdefault(m[1], []).append(len(open_tags))
            open_tags.append((m[1], m.start()))
            has_example.append(False)
            continue
        if not stack_index.get(m[2]):
            continue
        i = stack_index[m[2]][-1]
        name, start = open_tags[i]
        nested_example = any(has_example[i:])
        for dropped, _ in open_tags[i:]:
            stack_index[dropped].pop()
        del open_tags[i:]
        del has_example[i:]
        is_example = _is_example_tag(name)
        if not (is_example and nested_example):
            blocks.append(Block("example" if is_example else "section", start, m.end(), f"<{name}>"))
        if i > 0 and (is_example or nested_example):
            has_example[i - 1] = True
    return blocks


def find_blocks(prompt: str) -> list[Block]:
    """Finds Markdown heading sections and XML tag blocks, ordered by position; fenced code is ignored."""
    headings, fenced_spans = _scan_markdown(prompt)
    blocks: list[Block] = []
    ends = [len(prompt)] * 6
    for level, start, title in reversed(headings):
        end = ends[level - 1]
        ends[level - 1 :] = [start] * (7 - level)
        blocks.append(Block("example" if _EXAMPLE.search(title) else "section", start, end, title))
    blocks += _xml_blocks(prompt, fenced_spans)
    return sorted(blocks, key=lambda b: (b.start, -b.end))
