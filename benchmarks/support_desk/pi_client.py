"""One real-model call through the pi coding-agent harness.

pi gets no tools, extensions, context files, skills, prompt templates, themes, MCP servers or project-local
files, so nothing except the system prompt and the user message reaches the model.

POSIX only: a timeout kills the process group with os.killpg.
"""

import json
import os
import signal
import subprocess
import tempfile
from concurrent.futures import CancelledError
from contextlib import suppress
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from threading import Event
from time import monotonic
from typing import IO, Any, TypedDict


class Provenance(TypedDict):
    date: str
    clastogen: str
    git_commit: str
    pi: str
    model: str
    pi_flags: list[str]
    openrouter_routing: dict[str, Any] | None


_Stream = int | IO[str] | None
_WORKER_ENV = "CLASTOGEN_BENCHMARK_WORKER"
_CLEANUP_TIMEOUT = 5.0
_OPENROUTER_PREFIX = "openrouter/"
MODEL = os.environ.get("BENCHMARK_MODEL", "openrouter/deepseek/deepseek-v4.1-flash")

RESULTS = Path(
    os.environ.get(
        "BENCHMARK_RESULTS",
        Path(__file__).parent / "results" / MODEL.removeprefix(_OPENROUTER_PREFIX).replace("/", "_"),
    )
)

PI_FLAGS = [
    "-p",
    "--no-session",
    "--no-tools",
    "--no-extensions",
    "--no-context-files",
    "--no-skills",
    "--no-prompt-templates",
    "--no-mcp",
    "--no-themes",
    "--no-approve",
    "--offline",
    "--thinking",
    "off",
    "--model",
    MODEL,
]


def write_atomic(path: Path, content: str) -> None:
    """Write UTF-8 text to a sibling temporary file and atomically replace path."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        tmp_path.replace(path)
    except BaseException:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink()
        raise


def _communicate(proc: subprocess.Popen[str], timeout: float, cancelled: Event | None) -> tuple[str | None, str | None]:
    if cancelled is None:
        return proc.communicate(timeout=timeout)
    deadline = monotonic() + timeout
    while not cancelled.is_set():
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        try:
            return proc.communicate(timeout=min(remaining, 0.2))
        except subprocess.TimeoutExpired as exc:
            if monotonic() >= deadline:
                raise subprocess.TimeoutExpired(proc.args, timeout, exc.output, exc.stderr) from exc
    raise CancelledError


def _kill_group(pid: int) -> None:
    with suppress(ProcessLookupError):  # The group may already have exited.
        os.killpg(pid, signal.SIGKILL)


def _terminate(proc: subprocess.Popen[str], *, own_group: bool) -> None:
    if own_group:
        _kill_group(proc.pid)
        with suppress(ProcessLookupError):
            proc.kill()
        with suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=_CLEANUP_TIMEOUT)
    else:
        with suppress(ProcessLookupError):
            proc.kill()
        proc.wait()


def run_group(
    cmd: list[str],
    timeout: float,
    stdin: _Stream = None,
    stdout: _Stream = None,
    stderr: _Stream = None,
    *,
    worker: bool = False,
    cancelled: Event | None = None,
) -> subprocess.CompletedProcess[str]:
    """Clean up the child on timeout or cancellation. A pytest worker owns the group of its model calls."""
    if cancelled is not None and cancelled.is_set():
        raise CancelledError
    own_group = worker or os.environ.get(_WORKER_ENV) != "1"
    env = {**os.environ, _WORKER_ENV: "1"} if worker else None
    with subprocess.Popen(
        cmd, start_new_session=own_group, env=env, text=True, stdin=stdin, stdout=stdout, stderr=stderr
    ) as proc:
        try:
            out, err = _communicate(proc, timeout, cancelled)
        except BaseException:
            _terminate(proc, own_group=own_group)
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def complete(system_prompt: str, user_message: str) -> str:
    proc = run_group(
        ["pi", *PI_FLAGS, "--system-prompt", system_prompt, user_message],
        timeout=120,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc.check_returncode()
    return proc.stdout


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, cwd=Path(__file__).parent
    ).stdout.strip()


def _pi_version() -> str:
    proc = run_group(["pi", "--version"], timeout=10, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    proc.check_returncode()
    return proc.stdout.strip()


def _routing() -> dict[str, Any] | None:
    """The OpenRouter provider pin pi applies to MODEL, read from pi's models.json."""
    path = Path.home() / ".pi" / "agent" / "models.json"
    if not path.exists() or not MODEL.startswith(_OPENROUTER_PREFIX):
        return None
    overrides = json.loads(path.read_text())["providers"]["openrouter"]["modelOverrides"]
    return overrides.get(MODEL.removeprefix(_OPENROUTER_PREFIX), {}).get("compat", {}).get("openRouterRouting")


def provenance() -> Provenance:
    """Everything needed to tell which code, harness and model produced a result; refuses a dirty tree."""
    if _git("status", "--porcelain"):
        raise RuntimeError("working tree is dirty: commit or stash before a benchmark run")
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "clastogen": version("clastogen"),
        "git_commit": _git("rev-parse", "HEAD"),
        "pi": _pi_version(),
        "model": MODEL,
        "pi_flags": PI_FLAGS,
        "openrouter_routing": _routing(),
    }
