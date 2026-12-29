import os
from collections.abc import Generator
from pathlib import Path

import pytest
from hypothesis import settings

pytest_plugins = ["pytester"]

Report = pytest.TestReport | pytest.CollectReport

# The same examples on every run, as in CI, so a failure comes from the change at hand. The weekly canary explores new ones.
settings.load_profile("ci")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport() -> Generator[None, Report, Report]:
    """Fails a skipped or xfailed test, because it checks nothing; only Windows, which has no process groups, may skip."""
    report = yield
    if os.name == "posix" and (report.skipped or hasattr(report, "wasxfail")):
        vars(report).pop("wasxfail", None)  # pytest does not count a failure that has this mark
        report.outcome = "failed"
        report.longrepr = f"{report.nodeid} is skipped or xfailed, so it checks nothing: repair it or delete it"
    return report


pytest_make_collect_report = pytest_runtest_makereport  # a module can skip itself too


@pytest.fixture
def subprocess_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment for pytester.runpytest_subprocess: the source tree on the path, UTF-8 for the report's non-ASCII text."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    monkeypatch.setenv("PYTHONUTF8", "1")
