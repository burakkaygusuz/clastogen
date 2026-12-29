"""Architectural contract tests enforcing layering, hygiene, and doc links."""

from __future__ import annotations

import ast
import importlib
import re
import sys
import tomllib
from dataclasses import is_dataclass
from pathlib import Path

from clastogen.core.config import ClastogenPluginState

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "clastogen"
PYTEST_PRIVATE_ALLOWED = Path("src/clastogen/execution/trial.py")

ALLOWED_PACKAGE_DEPS: dict[str, frozenset[str]] = {
    "<root>": frozenset({"core", "mutation", "stats"}),
    "stats": frozenset(),
    "demo": frozenset(),
    "core": frozenset({"stats"}),
    "mutation": frozenset({"core"}),
    "execution": frozenset({"core", "mutation", "stats"}),
    "reporting": frozenset({"core", "stats"}),
    "pytest_plugin": frozenset({"core", "execution", "mutation", "reporting"}),
}
PYTEST_FREE_PACKAGES = frozenset({"stats", "mutation"})
PYTEST_FREE_FILES = frozenset({Path("src/clastogen/demo/mock_agent.py")})
CODE_DIRS = ("src", "benchmarks", "examples", "fuzz", "scripts", "tests")
MAX_FILE_LINES = 250
DOC_DIRS = (".github", "benchmarks", "docs", "examples", "skills")

_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_BACKTICK_CODE_RE = re.compile(r"`([^`\n]+)`")
_REPO_PATH_RE = re.compile(r"(?<![\w./-])(?:src|tests|docs|examples|scripts|benchmarks|skills|fuzz|\.github)/[\w./-]+")


def _module_name_for(path: Path) -> str:
    parts = list(path.relative_to(SRC_ROOT.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _package_of(module: str) -> str:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else "<root>"


def _known_modules() -> set[str]:
    return {_module_name_for(path) for path in SRC_ROOT.rglob("*.py")}


def _resolve_import_from(current: str, is_pkg_init: bool, node: ast.ImportFrom, known: set[str]) -> list[str]:
    if node.level == 0:
        base = node.module or ""
    else:
        parts = current.split(".")
        anchor = parts if is_pkg_init else parts[:-1]
        trim = node.level - 1
        if trim > len(anchor):
            return []
        prefix = anchor[: len(anchor) - trim]
        base = ".".join([*prefix, node.module] if node.module is not None else prefix)
    if not base:
        return []
    return [f"{base}.{a.name}" if a.name != "*" and f"{base}.{a.name}" in known else base for a in node.names]


def _collect_imports(path: Path, known: set[str]) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    current = _module_name_for(path)
    is_pkg_init = path.name == "__init__.py"
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.extend(_resolve_import_from(current, is_pkg_init, node, known))
    return imports


def _build_module_graph() -> dict[str, set[str]]:
    known = _known_modules()
    graph: dict[str, set[str]] = {mod: set() for mod in known}
    for path in sorted(SRC_ROOT.rglob("*.py")):
        src_mod = _module_name_for(path)
        for target in _collect_imports(path, known):
            if target in known and target != src_mod:
                graph[src_mod].add(target)
    return graph


def _find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    state: dict[str, int] = {}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            status = state.get(nxt, 0)
            if status == 1:
                cycles.append([*stack[stack.index(nxt) :], nxt])
            elif status == 0:
                dfs(nxt)
        stack.pop()
        state[node] = 2

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            dfs(node)
    return cycles


def _doc_files() -> list[Path]:
    nested = (path for name in DOC_DIRS for path in (REPO_ROOT / name).rglob("*.md"))
    return sorted([*REPO_ROOT.glob("*.md"), *nested])


def test_package_import_dag() -> None:
    known = _known_modules()
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        src_pkg = _package_of(_module_name_for(path))
        assert src_pkg in ALLOWED_PACKAGE_DEPS, f"unregistered package: {src_pkg}"
        allowed = ALLOWED_PACKAGE_DEPS[src_pkg]
        rel = path.relative_to(REPO_ROOT)
        for target in _collect_imports(path, known):
            if target != "clastogen" and not target.startswith("clastogen."):
                continue
            dst_pkg = _package_of(target)
            if dst_pkg != src_pkg and dst_pkg not in allowed:
                violations.append(f"{rel}: {src_pkg} -> {dst_pkg} ({target})")
    assert not violations, "Disallowed package imports:\n" + "\n".join(sorted(set(violations)))


def test_no_module_import_cycles() -> None:
    cycles = _find_cycles(_build_module_graph())
    formatted = [" -> ".join(cycle) for cycle in cycles]
    assert not cycles, "Module import cycles detected:\n" + "\n".join(formatted)


def test_pytest_import_boundaries() -> None:
    known = _known_modules()
    free_violations: list[str] = []
    private_violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT)
        pkg = _package_of(_module_name_for(path))
        for target in _collect_imports(path, known):
            top = target.split(".", 1)[0]
            if (pkg in PYTEST_FREE_PACKAGES or rel in PYTEST_FREE_FILES) and top in {"pytest", "_pytest"}:
                free_violations.append(f"{rel}: {target}")
            if top == "_pytest" and rel != PYTEST_PRIVATE_ALLOWED:
                private_violations.append(f"{rel}: {target}")
    assert not free_violations, "pytest imported in pytest-free package:\n" + "\n".join(free_violations)
    assert not private_violations, f"_pytest allowed only in {PYTEST_PRIVATE_ALLOWED}:\n" + "\n".join(
        private_violations
    )


def test_module_level_imports_are_declared_dependencies() -> None:
    """The development environment has more packages than a user has. Ruff allows no other import (PLC0415)."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {re.split(r"[^\w-]", requirement)[0] for requirement in project["dependencies"]}
    for path in SRC_ROOT.rglob("*.py"):
        imported = set(re.findall(r"^(?:from|import) (\w+)", path.read_text(encoding="utf-8"), re.MULTILINE))
        undeclared = imported - {*sys.stdlib_module_names, *declared, "_pytest", "clastogen"}
        assert not undeclared, f"{path.relative_to(REPO_ROOT)}: pyproject.toml does not declare {undeclared}"


def test_dataclasses_are_frozen() -> None:
    for name in sorted(_known_modules()):
        for attr, value in vars(importlib.import_module(name)).items():
            if isinstance(value, type) and is_dataclass(value) and value is not ClastogenPluginState:
                assert value.__dataclass_params__.frozen, f"{name}.{attr} must be frozen"


def test_no_inline_opt_outs() -> None:
    """An exception belongs in ruff.toml or ty.toml, where promises.json shows it."""
    opt_out = re.compile(r"# *(?:ruff: *)?noqa|# *(?:ty|type): *ignore|# *pragma:|\bimport\b.*\bcast\b|\.cast\(")
    found = [
        f"{path.relative_to(REPO_ROOT)}:{number}: {line.strip()}"
        for directory in CODE_DIRS
        for path in sorted((REPO_ROOT / directory).rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if opt_out.search(line)
    ]
    assert not found, "Fix the cause instead of switching the check off:\n" + "\n".join(found)


def test_python_file_line_limit() -> None:
    oversized: list[str] = []
    for directory in CODE_DIRS:
        base = REPO_ROOT / directory
        for path in sorted(base.rglob("*.py")):
            lines = len(path.read_text(encoding="utf-8").splitlines())
            if lines > MAX_FILE_LINES:
                oversized.append(f"{path.relative_to(REPO_ROOT)}: {lines} lines")
    assert not oversized, f"Files exceeding {MAX_FILE_LINES} lines:\n" + "\n".join(oversized)


def test_doc_internal_paths_exist() -> None:
    missing: list[str] = []
    for doc in _doc_files():
        rel_doc = doc.relative_to(REPO_ROOT)
        text = doc.read_text(encoding="utf-8")
        for target in _MARKDOWN_LINK_RE.findall(text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            file_part = target.split("#", 1)[0]
            if file_part and not (doc.parent / file_part).exists():
                missing.append(f"{rel_doc}: link {target}")
        for snippet in _BACKTICK_CODE_RE.findall(text):
            for match in _REPO_PATH_RE.findall(snippet):
                cleaned = match.rstrip(".,:;)'\"")
                if not (REPO_ROOT / cleaned).exists():
                    missing.append(f"{rel_doc}: path {cleaned}")
    assert not missing, "Broken doc paths:\n" + "\n".join(missing)
