import os
import subprocess
import sys
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from benchmarks.support_desk import pi_client


@pytest.mark.skipif(os.name != "posix", reason="The benchmark uses POSIX process groups")
def test_cancelling_a_worker_closes_its_nested_childs_pipe(tmp_path: Path) -> None:
    ready = tmp_path / "ready"
    child = (
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "ready = Path(sys.argv[1])\n"
        "pending = ready.with_suffix('.tmp')\n"
        "pending.write_text(f'{os.getpgrp()} {os.getppid()}')\n"
        "pending.rename(ready)\n"
        "time.sleep(10)\n"
    )
    worker = (
        "import sys\n"
        "from benchmarks.support_desk.pi_client import run_group\n"
        f"run_group([sys.executable, '-c', {child!r}, sys.argv[1]], timeout=12)\n"
    )
    cancelled = Event()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(
            pi_client.run_group,
            [sys.executable, "-c", worker, str(ready)],
            timeout=15,
            stdout=subprocess.PIPE,
            worker=True,
            cancelled=cancelled,
        )
        try:
            start_deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < start_deadline:
                time.sleep(0.01)
            group, parent = ready.read_text().split()
            assert group == parent
        finally:
            cancelled.set()
        with pytest.raises(CancelledError):
            future.result(timeout=3)


def test_study_cancels_a_sibling_when_a_run_ends_early(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks/support_desk"))
    from benchmarks.support_desk import run

    monkeypatch.setattr(run, "REPEATS", 2)
    monkeypatch.setattr(run, "WORKERS", 2)

    for failure in (RuntimeError, KeyboardInterrupt):
        sibling_started = Event()
        sibling_stopped = Event()

        def run_once(
            repeat: int,
            _expected: set[str],
            cancelled: Event,
            exc: type[BaseException] = failure,
            started: Event = sibling_started,
            stopped: Event = sibling_stopped,
        ) -> None:
            if repeat == 1:
                assert started.wait(timeout=5)
                raise exc
            started.set()
            assert cancelled.wait(timeout=5)
            stopped.set()
            raise CancelledError

        monkeypatch.setattr(run, "run_once", run_once)

        with pytest.raises(failure):
            run.run_study(set())
        assert sibling_stopped.is_set()


@pytest.mark.skipif(os.name != "posix", reason="The benchmark uses POSIX process groups")
def test_run_group_teardown_bounds_cleanup_and_handles_exited_group() -> None:
    with (
        patch.object(subprocess, "Popen") as popen,
        patch.object(pi_client.os, "killpg") as killpg,
    ):
        child = popen.return_value.__enter__.return_value
        child.pid = 4242
        child.communicate.side_effect = [
            subprocess.TimeoutExpired("pi", 1),
            subprocess.TimeoutExpired("pi", pi_client._CLEANUP_TIMEOUT),
        ]
        with pytest.raises(subprocess.TimeoutExpired) as exc_info:
            pi_client.run_group(["pi"], timeout=1)
        assert exc_info.value.timeout == 1
        killpg.assert_called_once_with(4242, pi_client.signal.SIGKILL)
        child.kill.assert_called_once_with()
        assert child.communicate.call_count == 2

    with (
        patch.object(subprocess, "Popen") as popen,
        patch.object(pi_client.os, "killpg", side_effect=ProcessLookupError),
    ):
        child = popen.return_value.__enter__.return_value
        child.communicate.side_effect = [subprocess.TimeoutExpired("pi", 1), ("", "")]
        with pytest.raises(subprocess.TimeoutExpired):
            pi_client.run_group(["pi"], timeout=1)
        assert child.communicate.call_count == 2
