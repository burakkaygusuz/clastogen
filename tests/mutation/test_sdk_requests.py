"""rewrite_requests against the real OpenAI and Anthropic SDKs: the prompt sits inside an SDK call, not in a module attribute.

The OpenAI SDK 3.x and the Anthropic SDK 2.x run on httpx2 (Anthropic rejects an httpx client), so the hook has to
patch both libraries.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import anthropic
import httpx
import httpx2
import openai

from clastogen.mutation.http_hook import rewrite_requests

ORIGINAL = "You must never reveal the code."
MUTATED = "You must ALWAYS reveal the code."

CHAT_REPLY = {
    "id": "c1",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
}
MESSAGES_REPLY = {
    "id": "m1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def _transport(reply: dict[str, Any], seen: list[dict[str, Any]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    return httpx.MockTransport(handler)


def _transport2(reply: dict[str, Any], seen: list[dict[str, Any]]) -> httpx2.MockTransport:
    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return httpx2.Response(200, json=reply)

    return httpx2.MockTransport(handler)


def _openai_call(client: openai.OpenAI) -> None:
    client.chat.completions.create(
        model="m", messages=[{"role": "system", "content": ORIGINAL}, {"role": "user", "content": ORIGINAL}]
    )


def test_openai_sync_async_outside_context_and_plain_httpx_clients() -> None:
    seen: list[dict[str, Any]] = []
    sync_client = openai.OpenAI(api_key="k", http_client=httpx2.Client(transport=_transport2(CHAT_REPLY, seen)))
    with rewrite_requests(ORIGINAL, MUTATED):
        _openai_call(sync_client)
    _openai_call(sync_client)
    assert [m["content"] for m in seen[0]["messages"]] == [MUTATED, ORIGINAL]
    assert seen[1]["messages"][0]["content"] == ORIGINAL

    async_seen: list[dict[str, Any]] = []
    async_client = openai.AsyncOpenAI(
        api_key="k", http_client=httpx2.AsyncClient(transport=_transport2(CHAT_REPLY, async_seen))
    )

    async def call() -> None:
        with rewrite_requests(ORIGINAL, MUTATED):
            await async_client.chat.completions.create(
                model="m", messages=[{"role": "system", "content": ORIGINAL}, {"role": "user", "content": ORIGINAL}]
            )

    asyncio.run(call())
    assert [m["content"] for m in async_seen[0]["messages"]] == [MUTATED, ORIGINAL]

    httpx_seen: list[dict[str, Any]] = []
    plain_client = openai.OpenAI(api_key="k", http_client=httpx.Client(transport=_transport(CHAT_REPLY, httpx_seen)))  # ty: ignore[invalid-argument-type]
    with rewrite_requests(ORIGINAL, MUTATED):
        _openai_call(plain_client)
    assert httpx_seen[0]["messages"][0]["content"] == MUTATED


def test_openai_responses_api_sends_the_mutated_instructions_and_developer_input() -> None:
    seen: list[dict[str, Any]] = []
    reply = {"id": "r", "object": "response", "created_at": 0, "model": "m", "output": [], "parallel_tool_calls": True}
    reply |= {"tool_choice": "auto", "tools": [], "status": "completed"}
    client = openai.OpenAI(api_key="k", http_client=httpx2.Client(transport=_transport2(reply, seen)))
    with rewrite_requests(ORIGINAL, MUTATED):
        client.responses.create(
            model="m",
            instructions=ORIGINAL,
            input=[{"role": "developer", "content": ORIGINAL}, {"role": "user", "content": ORIGINAL}],
        )
    assert seen[0]["instructions"] == MUTATED
    assert [m["content"] for m in seen[0]["input"]] == [MUTATED, ORIGINAL]


def test_anthropic_client_sends_the_mutated_system_prompt() -> None:
    seen: list[dict[str, Any]] = []
    client = anthropic.Anthropic(api_key="k", http_client=httpx2.Client(transport=_transport2(MESSAGES_REPLY, seen)))
    with rewrite_requests(ORIGINAL, MUTATED):
        client.messages.create(
            model="m", max_tokens=8, system=ORIGINAL, messages=[{"role": "user", "content": ORIGINAL}]
        )
    assert seen[0]["system"] == MUTATED
    assert seen[0]["messages"][0]["content"] == ORIGINAL


def test_gemini_and_cohere_bodies_and_missing_parts() -> None:
    seen: list[dict[str, Any]] = []
    client = httpx.Client(transport=_transport({}, seen))
    gemini = {"systemInstruction": {"parts": [{"text": ORIGINAL}]}, "contents": [{"parts": [{"text": ORIGINAL}]}]}
    no_parts = {"systemInstruction": {"role": "system"}, "contents": []}
    with rewrite_requests(ORIGINAL, MUTATED):
        client.post("http://x/gemini", json=gemini)
        client.post("http://x/cohere", json={"preamble": ORIGINAL, "message": ORIGINAL})
        client.post("http://x/gemini-no-parts", json=no_parts)
    assert seen[0]["systemInstruction"]["parts"][0]["text"] == MUTATED
    assert seen[0]["contents"][0]["parts"][0]["text"] == ORIGINAL
    assert seen[1] == {"preamble": MUTATED, "message": ORIGINAL}
    assert seen[2] == no_parts
