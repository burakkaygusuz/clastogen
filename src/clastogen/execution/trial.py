"""Reruns a collected test as one trial on fresh fixtures.

This is the only module that touches pytest internals (`Function._request`, `TopRequest._fixture_defs`,
`tmppath_result_key`, `caplog_handler_key`, `TestCaseFunction`, `evaluate_xfail_marks`): pytest offers no public way to re-execute function-scoped fixtures, and pytest-rerunfailures
relies on the same private API; nor a public way to evaluate xfail marks.
"""

import sys
from typing import Any

import pytest
from _pytest.logging import caplog_handler_key
from _pytest.skipping import evaluate_xfail_marks
from _pytest.tmpdir import tmppath_result_key
from _pytest.unittest import TestCaseFunction

from clastogen.core.exceptions import TrialError, TrialSkipped
from clastogen.core.models import ErrorKind


def expected_to_fail(item: pytest.Item) -> bool:
    """True when pytest would treat the test as xfail; a condition that cannot be evaluated counts as False, so pytest reports it at setup."""
    if not item.config.pluginmanager.hasplugin("skipping") or item.config.getoption("runxfail", False):
        return False
    try:
        return bool(evaluate_xfail_marks(item))
    except pytest.fail.Exception:
        return False


def _reset_function_fixtures(item: pytest.Item) -> None:
    """Tears down and re-executes all function-scoped fixtures for honest, isolated trials."""
    if not isinstance(item, pytest.Function) or isinstance(item, TestCaseFunction):
        raise TypeError(f"Cannot reset fixtures for '{item.nodeid}': only Python test functions are supported.")
    req = item._request
    fixture_defs = req._fixture_defs
    function_defs = [(name, fd) for name, fd in fixture_defs.items() if fd.scope == "function"]

    if function_defs:
        item.stash.setdefault(tmppath_result_key, {})
    request: Any = req  # finish is annotated for a SubRequest only
    for _, fixturedef in reversed(function_defs):
        fixturedef.finish(request=request)

    for name, _ in function_defs:
        del fixture_defs[name]

    refreshed: dict[str, object] = {}
    try:
        for name, _ in function_defs:
            new_val = req.getfixturevalue(name)
            if name in item.funcargs:
                refreshed[name] = new_val
    except BaseException:
        for name, fixturedef in function_defs:
            fixture_defs.setdefault(name, fixturedef)
        raise

    item.funcargs.update(refreshed)

    if (caplog_handler := item.stash.get(caplog_handler_key, None)) is not None:
        caplog_handler.clear()


def soft_failed(config: pytest.Config, clear: bool = False) -> bool:
    """True when pytest-check recorded a soft failure; it raises only in makereport, so a trial must read it here.

    clear drops the recorded failures, so a trial's failures are not charged to the real test. Other soft-assert plugins are not detected.
    """
    plugin = sys.modules.get("pytest_check.plugin")
    check_log = sys.modules.get("pytest_check.check_log")
    # a blocked plugin (-p no:check) is registered as None, so is_registered(None) would be True
    if plugin is None or check_log is None or not config.pluginmanager.is_registered(plugin):
        return False
    any_failures = getattr(check_log, "any_failures", None)
    clear_failures = getattr(check_log, "clear_failures", None)
    if any_failures is None or not any_failures():
        return False
    if clear and clear_failures is not None:
        clear_failures()
    return True


_RESET_FAILED = "fixture reset failed"
_BODY_ERROR = "unexpected execution error"


def _prepare_trial(item: pytest.Item) -> None:
    """Resets function fixtures before running the test body; any reset or soft failure invalidates the trial."""
    try:
        _reset_function_fixtures(item)
    except pytest.exit.Exception:
        raise
    except (pytest.skip.Exception, pytest.xfail.Exception) as exc:
        raise TrialSkipped from exc
    except (Exception, pytest.fail.Exception, SystemExit) as exc:
        raise TrialError(ErrorKind.FIXTURE_RESET, f"{_RESET_FAILED}: {type(exc).__name__}") from exc
    if soft_failed(item.config, clear=True):
        raise TrialError(ErrorKind.FIXTURE_RESET, f"{_RESET_FAILED}: soft failure")


def _observe(item: pytest.Item) -> bool:
    """Runs the test body and returns True on pass, False on assertion/soft failure, or raises TrialSkipped/TrialError."""
    try:
        item.runtest()
    except pytest.exit.Exception:
        raise
    except (pytest.skip.Exception, pytest.xfail.Exception) as exc:
        raise TrialSkipped from exc
    except (AssertionError, pytest.fail.Exception):
        return False
    except ExceptionGroup as exc:
        if exc.split(AssertionError)[1] is None:
            return False
        raise TrialError(ErrorKind.TEST_BODY, f"{_BODY_ERROR}: {type(exc).__name__}") from exc
    except (Exception, SystemExit) as exc:
        raise TrialError(ErrorKind.TEST_BODY, f"{_BODY_ERROR}: {type(exc).__name__}") from exc
    return not soft_failed(item.config, clear=True)


def run_trial(item: pytest.Item) -> bool:
    try:
        _prepare_trial(item)
        return _observe(item)
    finally:
        soft_failed(item.config, clear=True)
