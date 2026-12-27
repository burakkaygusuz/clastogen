from __future__ import annotations

import importlib
import logging
import sys
import types
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from functools import reduce
from unittest.mock import patch

from clastogen.core.exceptions import TrialError
from clastogen.core.models import ErrorKind
from clastogen.mutation.http_hook import rewrite_requests

logger = logging.getLogger(__name__)


def resolve_target(target_spec: str) -> tuple[object, str]:
    """Resolves 'module:attr' or 'module:Class.attr' (dots after the colon walk nested attributes) into (owner, attr)."""
    module_name, sep, attr_path = target_spec.partition(":")
    if not sep or not module_name or not attr_path:
        raise ValueError(f"Target '{target_spec}' must be 'module:attr' or 'module:Class.attr'")
    *owner_path, attr = attr_path.split(".")
    owner = reduce(getattr, owner_path, importlib.import_module(module_name))
    if not hasattr(owner, attr):
        raise AttributeError(f"Object {owner!r} has no attribute '{attr}'")
    return owner, attr


def _aliasing_modules(owner: object, attr: str, original: object) -> list[types.ModuleType]:
    """Modules other than owner that bound the same non-empty string object under the same name, e.g. via `from agent import PROMPT`.

    Identity, not equality: an equal copy in another module (`PROMPT = agent.PROMPT.strip()`) may be an unrelated prompt, so it is not patched.
    """
    if not isinstance(original, str) or not original:
        return []
    modules: list[object] = list(sys.modules.values())
    return [
        mod
        for mod in modules
        if isinstance(mod, types.ModuleType) and mod is not owner and vars(mod).get(attr) is original
    ]


@contextmanager
def override_prompt(target_spec: str, mutated_text: str) -> Generator[str, None, None]:
    """Temporarily replaces the target attribute, and every same-name module alias of it, with mutated_text.

    unittest.mock.patch.object restores descriptors such as @classmethod and removes shadow attributes
    on classes that only inherited the target. Non-string targets are patched on the resolved owner only
    (module aliasing applies only to non-empty string objects).
    """
    if not isinstance(mutated_text, str):
        raise TypeError(f"mutated_text must be a string, got {type(mutated_text).__name__}")

    owner, attr = resolve_target(target_spec)
    original = getattr(owner, attr)
    if original is None:
        raise TypeError(f"Target '{target_spec}' resolved to None, expected a prompt string.")

    aliases = _aliasing_modules(owner, attr, original)
    with ExitStack() as stack:
        for target in (owner, *aliases):
            stack.enter_context(patch.object(target, attr, mutated_text))
        logger.debug("Injected prompt into target '%s' (%d module alias(es))", target_spec, len(aliases))
        yield mutated_text


@contextmanager
def inject_prompt(target: str, prompt: str) -> Generator[None, None, None]:
    """Install both patches together. Roll back partial setup without catching trial exceptions."""
    with ExitStack() as stack:
        try:
            stack.enter_context(rewrite_requests(getattr(*resolve_target(target)), prompt))
            stack.enter_context(override_prompt(target, prompt))
        except Exception as exc:
            raise TrialError(ErrorKind.INJECTION, f"prompt injection failed: {type(exc).__name__}") from exc
        yield
