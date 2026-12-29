"""promises.json lists what users and CI rely on. It is written by hand, so the code cannot change a promise silently."""

import inspect
import json
import re
import tomllib
from collections.abc import Callable
from dataclasses import MISSING, fields, replace
from pathlib import Path
from typing import get_args
from unittest.mock import Mock

import pytest

import clastogen
from clastogen import Decision, PromptMutator
from clastogen.core.config import ClastogenParams
from clastogen.core.models import BaselineState, ErrorKind, MutantStatus
from clastogen.mutation.operators import OperatorName
from clastogen.pytest_plugin import plugin
from clastogen.reporting.format import KILL_HINTS, STATUS_STYLES
from clastogen.reporting.render import render_json
from clastogen.reporting.scoring import summarize
from scripts import check
from tests.plugin.test_records import EXECUTION, SENT

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMISES = Path(__file__).with_name("promises.json")

EVERY_OPERATOR_PROMPT = """# Refunds
You must never approve refunds over $50 unless a manager agrees.
Reply in at most 3 sentences to every customer.

# Example
User: refund me. Agent: I need approval first.

# Tone
Stay calm, polite and friendly in all replies, whatever the customer writes to you."""


def _signature(function: Callable[..., object]) -> str:
    """Names, order and defaults of the parameters."""
    signature = inspect.signature(function)
    bare = [p.replace(annotation=inspect.Parameter.empty) for p in signature.parameters.values()]
    return str(signature.replace(parameters=bare, return_annotation=inspect.Signature.empty))


def _options() -> list[str]:
    parser = Mock(spec=pytest.Parser)
    plugin.pytest_addoption(parser)
    return [call.args[0] for call in parser.getgroup.return_value.addoption.call_args_list]


def _shape(value: object) -> object:
    """Replaces each value of a JSON report with its type; a list shows its first row."""
    if isinstance(value, dict):
        return {key: _shape(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_shape(v) for v in value[:1]]
    return type(value).__name__


def _json_report() -> object:
    executions = [replace(EXECUTION, mutant_id="a"), replace(EXECUTION, status=MutantStatus.KILLED, error_kind=None)]
    summary = summarize(executions, SENT.constraints, SENT.oracle, SENT.unmutated, SENT.tests, SENT.probe_gaps)
    return _shape(json.loads(render_json(summary, executions, SENT.baselines)))


def _promises() -> dict[str, object]:
    ruff, ty, project = (
        tomllib.loads((REPO_ROOT / name).read_text(encoding="utf-8"))
        for name in ("ruff.toml", "ty.toml", "pyproject.toml")
    )
    workflow = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    public = {name: getattr(clastogen, name) for name in clastogen.__all__ if name != "Decision"}
    mutants = PromptMutator("app:PROMPT").generate_mutants(EVERY_OPERATOR_PROMPT, 40)
    return {
        "python": {name: _signature(value) for name, value in public.items()},
        "marker": _signature(ClastogenParams),
        "options": _options(),
        "decisions": list(Decision),
        "statuses": list(MutantStatus),
        "baseline_states": list(BaselineState),
        "error_kinds": list(ErrorKind),
        "mutant_ids": {m.id: m.operator_name for m in mutants},
        "json_report": _json_report(),
        "dependencies": project["project"]["dependencies"],
        "checks": [*check.CHECKS, *check.COVERAGE],
        "ci": re.findall(r"run: (.*check\.py.*)", workflow),
        "ruff": ruff["lint"],
        "ty": ty,
        "pytest": project["tool"]["pytest"],
        "coverage": project["tool"]["coverage"],
    }


def test_promises_are_kept() -> None:
    """Fix the code when this fails. Edit promises.json only when the task asks for the change."""
    actual = json.dumps(_promises(), indent=2, ensure_ascii=False).splitlines()
    assert actual == PROMISES.read_text(encoding="utf-8").splitlines()


def _guide(after: str) -> str:
    """The paragraph or table of the guide that starts with the text after."""
    guide = (REPO_ROOT / "docs/guide.md").read_text(encoding="utf-8")
    assert after in guide
    return guide.partition(after)[2].partition("\n\n")[0]


def test_guide_and_hints_match_the_code() -> None:
    assert re.findall(r"^\| `([A-Z]+)`", _guide("| Status "), re.MULTILINE) == list(MutantStatus)
    assert set(STATUS_STYLES) == set(MutantStatus)
    assert {"--clastogen", *re.findall(r"^\| `(--[\w-]+)", _guide("| Option "), re.MULTILINE)} == set(_options())

    # Order counts: a marker may pass its arguments by position.
    documented = re.findall(r"^\| `(\w+)`\s+\| (\S+)", _guide("| Setting "), re.MULTILINE)
    defaults = [(f.name, f.default) for f in fields(ClastogenParams) if f.default is not MISSING]
    assert [(k, None if v in ("Measured", "`None`") else float(v)) for k, v in documented] == defaults

    operators = re.findall(r"`(\w+)`(?=[^|]*\|[^|]*\|$)", _guide("| Operator "), re.MULTILINE)
    assert set(operators) == set(get_args(OperatorName)) == set(KILL_HINTS)

    error_kinds = _guide("each `ERROR` has an `error_kind`: ").partition(".")[0]
    assert set(re.findall(r"`(\w+)`", error_kinds)) == set(ErrorKind)
