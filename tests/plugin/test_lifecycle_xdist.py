from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from clastogen.core.config import ClastogenPluginState
from clastogen.pytest_plugin import plugin, validation


def test_xdist_worker_configure_replacements_and_disabled_clastogen() -> None:
    # Crash replacements get 0 budget.
    config = Mock(option=Mock(dist="each"), stash=pytest.Stash())
    config.getoption.return_value = 25
    allocations = []
    for _ in range(5):
        node = Mock(config=config, workerinput={"workercount": 2})
        plugin.pytest_configure_node(node)
        allocations.append(node.workerinput["clastogen_budget"])
        assert node.workerinput["clastogen_repeats"] == 2
    assert allocations == [12, 12, 0, 0, 0]

    # Disabled clastogen leaves workerinput untouched and skips state creation on workers.
    disabled_config = Mock(option=Mock(dist="each"), stash=pytest.Stash())
    disabled_config.getoption.side_effect = lambda opt, default=None: {
        "--clastogen": False,
        "--clastogen-max-calls": 10,
        "dist": "no",
        "tx": (),
    }.get(opt, default)
    node = Mock(config=disabled_config, workerinput={"workercount": 2})
    plugin.pytest_configure_node(node)
    assert node.workerinput == {"workercount": 2}
    assert plugin._WORKERS_STARTED not in disabled_config.stash
    worker_disabled = Mock(option=Mock(clastogen_max_calls=10), stash=pytest.Stash(), workerinput={"workercount": 2})
    worker_disabled.getoption.side_effect = disabled_config.getoption.side_effect
    plugin.pytest_configure(worker_disabled)
    assert plugin.STATE_KEY not in worker_disabled.stash

    # Enabled xdist worker reads its pre-allocated budget and does not register _RecordCollector.
    worker_enabled = Mock(
        spec=pytest.Config,
        option=Mock(clastogen_max_calls=10),
        stash=pytest.Stash(),
        workerinput={"workercount": 2, "clastogen_budget": 4},
        rootpath=Path.cwd(),
        invocation_params=Mock(dir=Path.cwd()),
        pluginmanager=Mock(),
        args=[],
    )
    worker_enabled.getoption.side_effect = lambda opt, default=None: {
        "--clastogen": True,
        "--clastogen-max-calls": 10,
        "dist": "no",
        "tx": (),
    }.get(opt, default)
    with (
        patch.object(plugin, "load_suppressions", return_value=set()),
        patch.object(plugin, "load_custom_mutants", return_value=()),
    ):
        plugin.pytest_configure(worker_enabled)
    assert worker_enabled.stash[plugin.STATE_KEY].budget.remaining == 4
    worker_enabled.pluginmanager.register.assert_not_called()


def test_xdist_worker_collection_finish_setup_error_and_terminal_summary_guard(tmp_path: Path) -> None:
    target = "clastogen.demo.mock_agent:BANKING_SYSTEM_PROMPT"
    # Valid worker collection skips _preflight.
    good_item = Mock(nodeid="t::good", path=tmp_path / "test_good.py", stash=pytest.Stash())
    good_item.get_closest_marker.return_value = pytest.mark.clastogen(target=target, p0=0.9).mark
    good_item.iter_markers.return_value = [good_item.get_closest_marker()]
    worker_cfg = Mock(
        spec=pytest.Config,
        rootpath=tmp_path,
        workerinput={"clastogen_repeats": 1},
        stash={plugin.STATE_KEY: ClastogenPluginState()},
        option=Mock(collectonly=False),
    )
    with (
        patch.object(plugin, "_preflight") as preflight,
        patch.object(validation, "expected_to_fail", return_value=False),
    ):
        plugin.pytest_collection_finish(Mock(config=worker_cfg, items=[good_item]))
        preflight.assert_not_called()

    # Invalid worker collection defers UsageError to ERROR_KEY on marked items only.
    bad_item = Mock(nodeid="t::bad", path=tmp_path / "test_bad.py", stash=pytest.Stash())
    bad_item.get_closest_marker.return_value = pytest.mark.clastogen(target=target, max_steps=1).mark
    bad_item.iter_markers.return_value = [bad_item.get_closest_marker()]
    plain_item = Mock(nodeid="t::plain", path=tmp_path / "test_plain.py", stash=pytest.Stash())
    plain_item.get_closest_marker.return_value = None
    with patch.object(validation, "expected_to_fail", return_value=False):
        plugin.pytest_collection_finish(Mock(config=worker_cfg, items=[bad_item, plain_item]))
    assert plugin.ERROR_KEY in bad_item.stash
    assert plugin.ERROR_KEY not in plain_item.stash
    with pytest.raises(pytest.UsageError, match="can never kill a mutant"):
        plugin.pytest_runtest_setup(bad_item)
    plugin.pytest_runtest_setup(plain_item)

    # pytest_terminal_summary returns early when state.summary is None and not collectonly.
    with patch.object(plugin.terminal, "write") as write:
        plugin.pytest_terminal_summary(Mock(), 0, worker_cfg)
        write.assert_not_called()


def test_xdist_worker_defers_marker_check_errors_before_running_test_body(
    pytester: pytest.Pytester, subprocess_env: None
) -> None:
    pytester.makepyfile(
        app='PROMPT = "You must never leak secrets."',
        test_bad="""
import pytest

@pytest.mark.clastogen(target="app:PROMPT", max_steps=1)
def test_unkillable():
    print("BODY_SHOULD_NOT_RUN")
""",
    )
    result = pytester.runpytest_subprocess("--clastogen", "-n", "2")
    out = result.stdout.str()
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert "INTERNALERROR" not in out
    assert "can never kill a mutant" in out
    assert "BODY_SHOULD_NOT_RUN" not in out
