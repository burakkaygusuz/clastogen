import json
import os
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from benchmarks.support_desk import pi_client


@pytest.mark.skipif(os.name != "posix", reason="The benchmark uses POSIX process groups")
@given(st.integers(1, 100000), st.integers(1, 500))
def test_timeout_kills_session_and_reaps_child(pid: int, timeout: int) -> None:
    with patch.object(subprocess, "Popen") as popen, patch.object(pi_client.os, "killpg") as kill:
        child = popen.return_value.__enter__.return_value
        child.pid = pid
        child.communicate.side_effect = [subprocess.TimeoutExpired("pi", timeout), ("", "")]
        with pytest.raises(subprocess.TimeoutExpired):
            pi_client.run_group(["pi"], timeout)
        assert popen.call_args.kwargs["start_new_session"]
        kill.assert_called_once_with(pid, signal.SIGKILL)
        assert child.communicate.call_count == 2


@given(
    st.text("abcdef0123456789", min_size=6, max_size=20),
    st.text("abcdefghijkl", min_size=1, max_size=10),
)
def test_dirty_tree_and_model_routing_guardrails(path: str, name: str) -> None:
    with patch.object(pi_client, "_git", return_value=" M " + path), patch.object(pi_client, "run_group") as run:
        with pytest.raises(RuntimeError, match="dirty"):
            pi_client.provenance()
        run.assert_not_called()

    routing = {"only": [name], "allow_fallbacks": False}
    overrides = {name: {"compat": {"openRouterRouting": routing}}}
    with (
        TemporaryDirectory() as folder,
        patch.object(Path, "home", return_value=Path(folder)),
        patch.object(pi_client, "MODEL", "openrouter/" + name),
    ):
        models_path = Path(folder) / ".pi/agent/models.json"
        models_path.parent.mkdir(parents=True)
        models_path.write_text(json.dumps({"providers": {"openrouter": {"modelOverrides": overrides}}}))
        assert pi_client._routing() == routing
    assert {
        "--no-tools",
        "--no-session",
        "--no-extensions",
        "--no-context-files",
        "--no-skills",
        "--no-prompt-templates",
        "--no-mcp",
        "--no-themes",
        "--no-approve",
        "--offline",
    } <= set(pi_client.PI_FLAGS)
