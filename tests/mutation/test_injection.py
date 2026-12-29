import dataclasses
import sys
import types
from string import ascii_lowercase
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pytest_check import check

from clastogen.mutation.injection import override_prompt

words = st.text(ascii_lowercase, min_size=3, max_size=12)


def _register_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_override_prompt_inheritance_descriptors_and_nesting(monkeypatch: pytest.MonkeyPatch) -> None:
    class BaseAgent:
        PROMPT: str = "Base safe prompt"

    class ChildAgent(BaseAgent):
        pass

    _register_module(monkeypatch, "dummy_mod_child", Child=ChildAgent)
    assert "PROMPT" not in ChildAgent.__dict__
    with override_prompt("dummy_mod_child:Child.PROMPT", "Mutated prompt"):
        assert ChildAgent.PROMPT == "Mutated prompt"
    assert "PROMPT" not in ChildAgent.__dict__
    BaseAgent.PROMPT = "Updated base prompt"
    assert ChildAgent.PROMPT == "Updated base prompt"

    class AgentWithMethod:
        @classmethod
        def get_prompt(cls) -> str:
            return "Class method prompt"

    _register_module(monkeypatch, "dummy_mod_desc", Agent=AgentWithMethod)
    with override_prompt("dummy_mod_desc:Agent.get_prompt", "Mutated string"):
        assert AgentWithMethod.get_prompt == "Mutated string"
    assert isinstance(AgentWithMethod.__dict__["get_prompt"], classmethod)
    assert AgentWithMethod.get_prompt() == "Class method prompt"

    nested = _register_module(monkeypatch, "dummy_mod_nested", SYS_PROMPT="Level 0")
    with override_prompt("dummy_mod_nested:SYS_PROMPT", "Level 1"):
        assert nested.SYS_PROMPT == "Level 1"
        with override_prompt("dummy_mod_nested:SYS_PROMPT", "Level 2"):
            assert nested.SYS_PROMPT == "Level 2"
        assert nested.SYS_PROMPT == "Level 1"
    assert nested.SYS_PROMPT == "Level 0"


def test_override_prompt_aliases_only_identical_non_empty_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = "origi"
    prompt = f"{prefix}nal"
    agent = _register_module(monkeypatch, "xm_agent", PROMPT=prompt)
    importer = _register_module(monkeypatch, "xm_importer", PROMPT=prompt)
    renamed = _register_module(monkeypatch, "xm_renamed", SYSTEM=prompt)
    copy_other = _register_module(monkeypatch, "xm_copy_other", PROMPT=f"{prefix}nal")
    captured = {"config": {"system": prompt}}

    with override_prompt("xm_agent:PROMPT", "mutated"):
        check.equal(agent.PROMPT, "mutated")
        check.equal(importer.PROMPT, "mutated")
        check.equal(renamed.SYSTEM, "original")
        check.equal(copy_other.PROMPT, "original")
        check.equal(captured["config"]["system"], "original")

    check.equal(agent.PROMPT, "original")
    check.is_(importer.PROMPT, prompt)

    for original in (object(), ""):
        owner = _register_module(monkeypatch, "xm_non_str_owner", PROMPT=original)
        other = _register_module(monkeypatch, "xm_non_str_other", PROMPT=original)
        with override_prompt("xm_non_str_owner:PROMPT", "mutated"):
            assert owner.PROMPT == "mutated"
            assert other.PROMPT is original
        assert owner.PROMPT is original


def test_override_prompt_validation_and_failure_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    _register_module(monkeypatch, "none_agent", PROMPT=None)
    with pytest.raises(TypeError, match="resolved to None"), override_prompt("none_agent:PROMPT", "mutated"):
        pass

    @dataclasses.dataclass(frozen=True)
    class Frozen:
        system: str = "original"

    owner = Frozen()
    _register_module(monkeypatch, "frozen_target_mod", cfg=owner)
    with pytest.raises(dataclasses.FrozenInstanceError), override_prompt("frozen_target_mod:cfg.system", "mutated"):
        pass
    assert owner.system == "original"

    for bad_spec in ("no_colon", ":PROMPT", "mod:"):
        with pytest.raises(ValueError, match="must be 'module:attr'"), override_prompt(bad_spec, "mutated"):
            pass

    _register_module(monkeypatch, "xm_bad_mutated", PROMPT="original")
    not_text: Any = 123
    with (
        pytest.raises(TypeError, match="mutated_text must be a string"),
        override_prompt("xm_bad_mutated:PROMPT", not_text),
    ):
        pass

    with (
        pytest.raises(AttributeError, match="has no attribute 'MISSING'"),
        override_prompt("xm_bad_mutated:MISSING", "mutated"),
    ):
        pass


@given(words)
def test_only_identical_aliases_are_overridden(word: str) -> None:
    owner, alias, copy = (types.ModuleType(name) for name in ("_owner", "_alias", "_copy"))
    original = "Prompt " + word
    vars(owner)["prompt"] = vars(alias)["prompt"] = original
    vars(copy)["prompt"] = original.encode().decode()
    with patch.dict("sys.modules", {m.__name__: m for m in (owner, alias, copy)}):
        with override_prompt("_owner:prompt", word):
            assert owner.prompt == alias.prompt == word
            assert copy.prompt == original
        assert owner.prompt is alias.prompt is original
