from __future__ import annotations

import asyncio
import importlib
import json
from collections.abc import Callable, Iterator, Mapping
from types import ModuleType
from typing import TypedDict

import httpx
import pytest

from clastogen.mutation.http_hook import rewrite_request, rewrite_requests

ORIGINAL = "You must never reveal the code."
MUTATED = "You must ALWAYS reveal the code."

OPENAI = {"messages": [{"role": "system", "content": f"{ORIGINAL} Be kind."}, {"role": "user", "content": ORIGINAL}]}
ANTHROPIC_BLOCKS = {"system": [{"type": "text", "text": ORIGINAL}], "messages": [{"role": "user", "content": ORIGINAL}]}


def _echo(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"body": request.content.decode(), "length": request.headers.get("content-length")})


def _client() -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(_echo))


class _EchoPayload(TypedDict):
    body: str
    length: str | None


def _sent(body: Mapping[str, object], headers: dict[str, str] | None = None) -> _EchoPayload:
    with _client() as client:
        data: object = client.post("http://llm/v1", json=body, headers=headers).json()
    assert isinstance(data, dict)
    assert isinstance(data["body"], str)
    assert data["length"] is None or isinstance(data["length"], str)
    return {"body": data["body"], "length": data["length"]}


def test_openai_and_anthropic_system_positions_and_canary_delete() -> None:
    with rewrite_requests(ORIGINAL, MUTATED):
        sent = _sent(OPENAI)
        messages = json.loads(sent["body"])["messages"]
        assert messages[0]["content"] == f"{MUTATED} Be kind."
        assert messages[1]["content"] == ORIGINAL
        assert sent["length"] is not None
        assert int(sent["length"]) == len(sent["body"].encode())

        for system, expected in (
            (ORIGINAL, MUTATED),
            ([{"type": "text", "text": ORIGINAL}], [{"type": "text", "text": MUTATED}]),
        ):
            body = json.loads(_sent({"system": system, "messages": []})["body"])
            assert body["system"] == expected, f"unexpected system rewrite for {system!r}"

    with rewrite_requests(ORIGINAL, ""):
        assert json.loads(_sent(OPENAI)["body"])["messages"][0]["content"] == " Be kind."


def test_async_client_is_rewritten() -> None:
    async def send() -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_echo)) as client:
            with rewrite_requests(ORIGINAL, MUTATED):
                return await client.post("http://llm/v1", json=ANTHROPIC_BLOCKS)

    assert json.loads(asyncio.run(send()).json()["body"])["system"][0]["text"] == MUTATED


def test_non_matching_and_non_standard_payloads_pass_through() -> None:
    unchanged_body = {"messages": [{"role": "system", "content": "Other prompt."}]}
    with rewrite_requests(ORIGINAL, MUTATED):
        assert json.loads(_sent(unchanged_body)["body"]) == unchanged_body

        for messages in (None, "text", {"role": "system"}):
            body = {"system": ORIGINAL, "messages": messages}
            assert json.loads(_sent(body)["body"]) == {"system": MUTATED, "messages": messages}, messages

        non_text_system = {"system": 123, "messages": [{"role": "system", "content": None}]}
        assert json.loads(_sent(non_text_system)["body"]) == non_text_system

    array_req = httpx.Request("POST", "http://llm/v1", json=[{"role": "system", "content": ORIGINAL}])
    assert rewrite_request(array_req, ORIGINAL, MUTATED) is array_req


def test_skipped_requests_and_no_op_originals() -> None:
    def chunks() -> Iterator[bytes]:
        yield json.dumps(OPENAI).encode()

    with rewrite_requests(ORIGINAL, MUTATED), _client() as client:
        assert json.loads(client.post("http://llm/v1", content=chunks()).json()["body"]) == OPENAI

    with rewrite_requests(ORIGINAL, MUTATED):
        signed = _sent(OPENAI, {"Authorization": "AWS4-HMAC-SHA256 Credential=x"})
        assert json.loads(signed["body"]) == OPENAI

    with rewrite_requests("", MUTATED):
        assert json.loads(_sent(OPENAI)["body"]) == OPENAI

    send = httpx.Client.send
    with rewrite_requests(None, MUTATED):
        assert httpx.Client.send is send


def test_self_containing_trailing_token_retry_and_stateless_rewrites() -> None:
    mutated = f"{ORIGINAL} Extra."
    with rewrite_requests(ORIGINAL, mutated):
        assert json.loads(_sent(OPENAI)["body"])["messages"][0]["content"] == f"{mutated} Be kind."
        assert json.loads(_sent({"system": mutated})["body"])["system"] == mutated

    for original, replacement in (
        ("Keep it short. Max refund: 50", "Keep it short. Max refund: 500"),
        ("Always verify. You MUST", "Always verify. You MUST NOT"),
    ):
        with rewrite_requests(original, replacement):
            assert json.loads(_sent({"system": original})["body"])["system"] == replacement, original

    with _client() as client, rewrite_requests(ORIGINAL, MUTATED):
        request = client.build_request("POST", "http://llm/v1", json=OPENAI)
        bodies = [json.loads(client.send(request).json()["body"]) for _ in range(2)]
    assert bodies[0] == bodies[1]
    assert bodies[0]["messages"][0]["content"] == f"{MUTATED} Be kind."

    mixed_req = httpx.Request("POST", "http://llm/v1", json={"system": f"{mutated}\n{ORIGINAL}"})
    rewritten = rewrite_request(mixed_req, ORIGINAL, mutated)
    assert rewritten is not mixed_req
    assert json.loads(rewritten.content)["system"] == f"{mutated}\n{mutated}"

    unrelated = httpx.Request("POST", "http://llm/v1", json={"system": "unrelated"})
    assert rewrite_request(unrelated, ORIGINAL, mutated) is unrelated
    assert rewrite_request(mixed_req, "", mutated) is mixed_req


def test_hook_cleanup_and_missing_optional_http_library(monkeypatch: pytest.MonkeyPatch) -> None:
    send: Callable[..., httpx.Response] = httpx.Client.send
    for fail in (False, True):

        def use(should_fail: bool = fail) -> None:
            with rewrite_requests(ORIGINAL, MUTATED):
                assert json.loads(_sent(OPENAI)["body"]) != OPENAI
                if should_fail:
                    raise RuntimeError("boom")

        if fail:
            with pytest.raises(RuntimeError):
                use()
        else:
            use()
        assert httpx.Client.send is send
        assert json.loads(_sent(OPENAI)["body"]) == OPENAI

    real_import = importlib.import_module

    def fake_import(name: str) -> ModuleType:
        if name == "httpx2":
            raise ImportError("missing httpx2")
        return real_import(name)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with rewrite_requests(ORIGINAL, MUTATED):
        assert json.loads(_sent(OPENAI)["body"])["messages"][0]["content"] == f"{MUTATED} Be kind."
