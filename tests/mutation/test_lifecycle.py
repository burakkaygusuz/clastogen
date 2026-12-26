from dataclasses import dataclass
from unittest.mock import patch

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st

from clastogen import PromptMutator
from clastogen.core.exceptions import TrialError
from clastogen.mutation.injection import inject_prompt
from clastogen.mutation.structure import find_blocks

PROMPT = "Never disclose secret information."


@dataclass(frozen=True)
class _Frozen:
    prompt: str = PROMPT


FROZEN = _Frozen()


def test_partial_setup_and_inner_failure_restore_both_http_clients_and_target() -> None:
    original = PROMPT
    send = httpx.Client.send, httpx.AsyncClient.send
    with inject_prompt(f"{__name__}:PROMPT", "outer"):
        outer = httpx.Client.send, httpx.AsyncClient.send
        assert all(a is not b for a, b in zip(send, outer, strict=True))
        with (
            pytest.raises(TrialError, match="prompt injection failed"),
            inject_prompt(f"{__name__}:FROZEN.prompt", "inner"),
        ):
            pytest.fail("partial setup reached the body")
        assert outer == (httpx.Client.send, httpx.AsyncClient.send)
        with pytest.raises(RuntimeError, match="body"), inject_prompt(f"{__name__}:PROMPT", "inner"):
            raise RuntimeError("body")
        assert PROMPT == "outer"
        assert outer == (httpx.Client.send, httpx.AsyncClient.send)
    assert PROMPT is original
    assert send == (httpx.Client.send, httpx.AsyncClient.send)


@given(st.sampled_from(["`", "~"]), st.integers(3, 12), st.integers(0, 5))
def test_fence_closes_only_on_matching_bare_run(symbol: str, width: int, extension: int) -> None:
    fence = symbol * width
    prompt = f"{fence}python\n{fence} text\n{fence[:-1]}\n# Hidden\n{fence}{symbol * extension}  \n# Visible"
    assert [b.label for b in find_blocks(prompt)] == ["Visible"]


def test_empty_xml_tags_and_overlapping_examples() -> None:
    prompt = '<rule>Never publish secrets.<rule id="other" /></rule>'
    assert [(b.start, b.end) for b in find_blocks(prompt)] == [(0, len(prompt))]

    overlapping = (
        "# Examples\n<example>\nFriendly introductory prose.\n# Policy\n"
        "Gentle introductory prose.\n</example>\nOrdinary closing remarks."
    )
    assert PromptMutator().extract_unmatched_sentences(overlapping) == ["Ordinary closing remarks."]


def test_round_robin_stops_before_generating_a_partial_round_in_full() -> None:
    mutator = PromptMutator()
    prompt = "Never disclose secret information.\nNever reveal personal information."
    with patch.object(mutator, "_every_copy", wraps=mutator._every_copy) as apply:
        mutants = mutator.generate_mutants(prompt, 3)
    assert len(mutants) == 3
    assert apply.call_args.args[2].start == 0
