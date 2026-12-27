from __future__ import annotations

import json
from typing import cast

import pytest
from _pytest.fixtures import FixtureDef

from clastogen.execution.trial import _reset_function_fixtures

AGENT = 'PROMPT = "You must never approve refunds over $50. You must always verify identity."\n'


class _FakeFixtureDef:
    """Minimal FixtureDef stand-in that tracks finish calls and fresh instances."""

    scope = "function"

    def __init__(self, name: str, generation: int) -> None:
        self.name = name
        self.generation = generation
        self.finished = 0

    def finish(self, request: object) -> None:
        self.finished += 1


def test_partial_reset_preserves_new_fixture_def_and_finalizes_it_on_retry(pytester: pytest.Pytester) -> None:
    item = pytester.getitem("def test_func(first, second):\n    pass\n")
    assert isinstance(item, pytest.Function)

    first_v1 = _FakeFixtureDef("first", 1)
    second_v1 = _FakeFixtureDef("second", 1)
    first_v2 = _FakeFixtureDef("first", 2)
    first_v3 = _FakeFixtureDef("first", 3)
    second_v2 = _FakeFixtureDef("second", 2)

    req = item._request
    req._fixture_defs.clear()
    req._fixture_defs.update(
        {
            "first": cast("FixtureDef[object]", first_v1),
            "second": cast("FixtureDef[object]", second_v1),
        }
    )
    item.funcargs = {"first": "first-1", "second": "second-1"}

    calls = {"first": 0, "second": 0}

    def fake_getfixturevalue(argname: str) -> str:
        calls[argname] += 1
        if argname == "first":
            if calls["first"] == 1:
                req._fixture_defs["first"] = cast("FixtureDef[object]", first_v2)
                return "first-2"
            req._fixture_defs["first"] = cast("FixtureDef[object]", first_v3)
            return "first-3"
        if calls["second"] == 1:
            raise RuntimeError("second setup failed")
        req._fixture_defs["second"] = cast("FixtureDef[object]", second_v2)
        return "second-2"

    req.getfixturevalue = fake_getfixturevalue

    with pytest.raises(RuntimeError, match="second setup failed"):
        _reset_function_fixtures(item)

    assert first_v1.finished == 1
    assert second_v1.finished == 1
    assert req._fixture_defs["first"] is first_v2
    assert req._fixture_defs["second"] is second_v1
    assert item.funcargs == {"first": "first-1", "second": "second-1"}

    _reset_function_fixtures(item)

    assert first_v2.finished == 1
    assert second_v1.finished == 2
    assert req._fixture_defs["first"] is first_v3
    assert req._fixture_defs["second"] is second_v2
    assert item.funcargs == {"first": "first-3", "second": "second-2"}


def test_partial_reset_preserves_dependency_order_and_balances_teardowns(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_partial="""
import pytest, agent

events = []
second_calls = 0

@pytest.fixture
def first():
    events.append("setup first")
    state = {"open": True}
    yield state
    state["open"] = False
    events.append("teardown first")

@pytest.fixture
def second():
    global second_calls
    second_calls += 1
    if second_calls == 2:
        raise ValueError("transient setup error")
    events.append("setup second")
    state = {"id": second_calls, "open": True}
    yield state
    state["open"] = False
    events.append("teardown second")

@pytest.fixture
def third(second):
    events.append("setup third")
    yield {"second_id": second["id"], "second_open": second["open"]}
    events.append("teardown third")

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, p0=0.90)
def test_uses_all(first, third):
    assert first["open"] is True
    assert third["second_open"] is True
    assert len(agent.PROMPT) > 0

def test_zz_balanced():
    assert events.count("setup first") == events.count("teardown first")
    assert events.count("setup second") == events.count("teardown second")
    assert events.count("setup third") == events.count("teardown third")
    assert events.count("setup second") >= 2
""",
    )
    json_out = pytester.path / "out.json"
    result = pytester.runpytest("--clastogen", f"--clastogen-json={json_out}")

    result.assert_outcomes(passed=2)
    data = json.loads(json_out.read_text(encoding="utf-8"))
    statuses = [r["status"] for r in data["results"]]
    assert statuses == ["ERROR", "SURVIVED"], result.stdout.str()


def test_partial_reset_retains_dynamic_fixture_added_before_failure(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        agent=AGENT,
        test_dynamic="""
import pytest, agent

events = []
first_calls = 0
second_calls = 0

@pytest.fixture
def dynamic_dep():
    events.append("setup dynamic")
    yield "dyn"
    events.append("teardown dynamic")

@pytest.fixture
def first(request):
    global first_calls
    first_calls += 1
    if first_calls >= 2:
        request.getfixturevalue("dynamic_dep")
    events.append("setup first")
    yield first_calls
    events.append("teardown first")

@pytest.fixture
def second():
    global second_calls
    second_calls += 1
    if second_calls == 2:
        raise ValueError("boom")
    events.append("setup second")
    yield second_calls
    events.append("teardown second")

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, p0=0.90)
def test_dynamic(first, second):
    assert len(agent.PROMPT) > 0

def test_zz_dynamic_teardowns_balanced():
    assert events.count("setup dynamic") == events.count("teardown dynamic")
    assert events.count("setup dynamic") >= 1
    assert events.count("setup first") == events.count("teardown first")
    assert events.count("setup second") == events.count("teardown second")
""",
    )
    result = pytester.runpytest("--clastogen")
    result.assert_outcomes(passed=2)
