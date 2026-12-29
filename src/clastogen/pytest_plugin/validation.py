from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pytest

from clastogen.core.config import ClastogenParams, ClastogenPluginState, RunPlan
from clastogen.execution.runner import kill_possible, plan_test
from clastogen.execution.trial import expected_to_fail
from clastogen.mutation.injection import resolve_target
from clastogen.mutation.mutator import PromptMutator


def _is_xdist_worker(config: pytest.Config) -> bool:
    return hasattr(config, "workerinput")


class _MarkedTest(NamedTuple):
    item: pytest.Item
    params: ClastogenParams
    prompt: str


def _fail_on_ignored_clastogen_dirs(directories: set[Path], rootpath: Path) -> None:
    """Raises when a directory below the rootdir holds a .clastogen/, which Clastogen would ignore silently."""
    for directory in sorted(directories):
        if rootpath.resolve() in directory.resolve().parents and (directory / ".clastogen").is_dir():
            raise pytest.UsageError(
                f"'{directory / '.clastogen'}' is ignored: Clastogen reads .clastogen/ only from the pytest rootdir '{rootpath}'. "
                "Move it there or set the rootdir (--rootdir, or an ini file in the project root)."
            )


def _check_clastogen_dir(config: pytest.Config) -> None:
    """Checks the invocation directory and the directory of each path argument for an ignored .clastogen/."""
    invoked = config.invocation_params.dir
    dirs = {invoked}
    for arg in config.args:
        path = invoked / arg.partition("::")[0]
        dirs.add(path if path.is_dir() else path.parent)
    _fail_on_ignored_clastogen_dirs(dirs, config.rootpath)


def _check_nested_clastogen_dirs(config: pytest.Config, test_dirs: set[Path]) -> None:
    """Checks each test directory, and every directory above it up to the rootdir, for an ignored .clastogen/."""
    rootpath = config.rootpath.resolve()
    nested: set[Path] = set()
    for directory in (d.resolve() for d in test_dirs):
        if rootpath in directory.parents:
            nested.update((directory, *directory.parents[: directory.parents.index(rootpath)]))
    _fail_on_ignored_clastogen_dirs(nested, rootpath)


def _workers(config: pytest.Config) -> int:
    """The xdist workers this process starts; --tx alone does not distribute, it needs a --dist mode."""
    if config.getoption("dist", "no") == "no" or not config.getoption("tx", ()):
        return 0
    from xdist.workermanage import parse_tx_spec_config  # --dist exists, so xdist is installed

    return len(parse_tx_spec_config(config))


def _validate_options(config: pytest.Config, enabled: bool) -> int | None:
    """Warns on inert flags when disabled and validates numeric option bounds; returns --clastogen-max-calls."""
    if not enabled and not _is_xdist_worker(config):
        inert = [
            "--" + key.replace("_", "-")
            for key, value in vars(config.option).items()
            if key.startswith("clastogen_") and value is not None and value is not False
        ]
        if inert:
            config.issue_config_time_warning(
                pytest.PytestConfigWarning(f"{', '.join(inert)} has no effect without --clastogen"), stacklevel=3
            )
    max_calls = config.getoption("--clastogen-max-calls", None)
    limit = max_calls if isinstance(max_calls, int) else None
    if limit is not None and limit < 1:
        raise pytest.UsageError(f"--clastogen-max-calls must be at least 1, got {limit}")
    fail_under = config.getoption("--clastogen-fail-under", None)
    if fail_under is not None and not 0 <= fail_under <= 100:
        raise pytest.UsageError(f"--clastogen-fail-under must be between 0 and 100, got {fail_under}")
    workers = _workers(config) if limit is not None else 0
    if limit is not None and workers > limit:
        raise pytest.UsageError(f"--clastogen-max-calls {limit} is below the {workers} xdist workers; each needs one")
    return limit


def _parse_marker(item: pytest.Item, marker: pytest.Mark) -> tuple[ClastogenParams, str]:
    """Validates the marker arguments and returns them with the current text of the target prompt."""
    try:
        params = ClastogenParams(*marker.args, **marker.kwargs)
    except (TypeError, ValueError) as exc:
        raise pytest.UsageError(f"Invalid @pytest.mark.clastogen arguments on '{item.nodeid}': {exc}") from exc
    if not isinstance(params.target, str) or not params.target:
        raise pytest.UsageError(
            f"Test '{item.nodeid}' marked with @pytest.mark.clastogen must specify a string 'target' argument (e.g. target='module:PROMPT')."
        )

    try:
        owner, final_attr = resolve_target(params.target)
    except Exception as exc:
        raise pytest.UsageError(f"Failed to resolve target '{params.target}' for test '{item.nodeid}': {exc}") from exc

    prompt_text = getattr(owner, final_attr)
    if not isinstance(prompt_text, str):
        raise pytest.UsageError(
            f"Target '{params.target}' in test '{item.nodeid}' must be a string, got {type(prompt_text).__name__}."
        )
    return params, prompt_text


def _validate_marked_items(items: list[pytest.Item]) -> list[_MarkedTest]:
    marked = [
        _MarkedTest(item, *_parse_marker(item, marker))
        for item in items
        if (marker := item.get_closest_marker("clastogen"))
    ]
    # A probe must sample the same mutants as every test of its target.
    probes = {m.params.target: m for m in marked if m.params.oracle_samples is not None}
    tests = {m.params.target: m for m in marked if m.params.oracle_samples is None}
    for current in marked:
        target = current.params.target
        if target not in probes or target not in tests:
            continue
        probe, test = (
            (current, tests[target]) if current.params.oracle_samples is not None else (probes[target], current)
        )
        if probe.params.max_mutants != test.params.max_mutants:
            raise pytest.UsageError(
                f"Probe '{probe.item.nodeid}' has max_mutants={probe.params.max_mutants} but test '{test.item.nodeid}' has "
                f"max_mutants={test.params.max_mutants} for target '{target}'; they must be equal."
            )
    return marked


def _check_marker(item: pytest.Item, params: ClastogenParams, state: ClastogenPluginState) -> None:
    """Raises when Clastogen would misread a marked test: a second clastogen marker, xfail, or an SPRT that cannot kill."""
    if len(list(item.iter_markers("clastogen"))) > 1:
        raise pytest.UsageError(
            f"Test '{item.nodeid}' has more than one @pytest.mark.clastogen; Clastogen reads only the closest one, "
            "so use one test per target."
        )
    if expected_to_fail(item):
        raise pytest.UsageError(
            f"Test '{item.nodeid}' is marked xfail; Clastogen mutates only tests that are expected to pass."
        )
    if params.oracle_samples is not None:
        return
    tests = state.records.tests.get(params.target, 1)
    try:
        possible = kill_possible(params, tests)
    except ValueError as exc:
        raise pytest.UsageError(
            f"Invalid statistical settings for '{item.nodeid}' after splitting alpha across {tests} test(s): {exc}"
        ) from exc
    if not possible:
        after = "the lowest baseline Clastogen accepts (8/10)" if params.p0 is None else f"p0={params.p0}"
        raise pytest.UsageError(
            f"Test '{item.nodeid}' can never kill a mutant: {params.max_steps} failed trial(s) stay below the SPRT "
            f"kill bound at {after}, alpha={params.alpha} split over {tests} test(s) of '{params.target}'. "
            "Raise max_steps or set p0."
        )


def _preflight(config: pytest.Config, state: ClastogenPluginState, marked: list[_MarkedTest]) -> None:
    """Controller-only preflight: validate custom mutants against prompts and build the optional cost preview."""
    checked: set[str] = set()
    preview: list[RunPlan] = []
    with_oracle = config.getoption("--clastogen-oracle", False)
    for item, params, prompt in marked:
        if state.custom_mutants and params.target not in checked:
            try:
                PromptMutator(params.target, state.custom_mutants).custom_mutants(prompt)
            except ValueError as exc:
                raise pytest.UsageError(f"{exc} (.clastogen/mutants.toml, used by '{item.nodeid}')") from exc
            checked.add(params.target)
        if config.option.collectonly:
            try:
                plan = plan_test(
                    item.nodeid, params, prompt, state.suppressed_mutants, with_oracle, state.custom_mutants
                )
            except ValueError as exc:
                raise pytest.UsageError(f"{exc} (used by '{item.nodeid}')") from exc
            preview.append(plan)
    state.preview = preview


def _count_target_tests(marked: list[_MarkedTest], repeats: int) -> dict[str, int]:
    """Counts non-probe tests per target, scaled by xdist --dist=each repeats."""
    counts = Counter(m.params.target for m in marked if m.params.oracle_samples is None)
    return {target: count * repeats for target, count in counts.items()}
