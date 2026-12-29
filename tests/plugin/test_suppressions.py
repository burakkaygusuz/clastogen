from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from clastogen.core.suppressions import load_suppressions
from clastogen.pytest_plugin import validation


def _write_suppressions(root: Path, text: str) -> None:
    (root / ".clastogen").mkdir(parents=True, exist_ok=True)
    (root / ".clastogen" / "suppressions.toml").write_text(text, encoding="utf-8")


def test_load_suppressions_empty_and_valid_toml(tmp_path: Path) -> None:
    for idx, text in enumerate((None, "", " \t\n", "# no suppressions yet\n")):
        root = tmp_path / f"empty_{idx}"
        root.mkdir()
        if text is not None:
            _write_suppressions(root, text)
        assert load_suppressions(root) == set(), f"text={text!r}"

    _write_suppressions(
        tmp_path,
        """
        [[suppressions]]
        mutant_id = "61886b971b7a"
        reason = "Model inherently adheres to constraint due to RLHF pretraining"

        [[suppressions]]
        mutant_id = "87a18f886222"
        reason = "Accepted business logic variation"
        """,
    )
    assert load_suppressions(tmp_path) == {"61886b971b7a", "87a18f886222"}


def test_load_suppressions_rejects_malformed_and_undecodable_files(tmp_path: Path) -> None:
    cases = (
        ("suppressions = 'abcdefabcdef'\n", "expected \\[\\[suppressions\\]\\] tables"),
        ("suppressions = ['abcdefabcdef']\n", "must be a table"),
        ("[[suppressions]]\nreason = 'x'\n", "missing 'mutant_id'"),
        ("[[suppressions]]\nmutant_id = 123\nreason = 'x'\n", "'mutant_id' must be a string"),
        ("[[suppressions]]\nmutant_id = 'abcdefabcdef'\n", "non-empty 'reason'"),
        ('[[suppressions]]\nmutant_id = "abc\\u001b[2J"\nreason = "x"\n', "control character in 'mutant_id'"),
        ('"\\u001b[2J" = 1\n', r"Unknown top-level key.*\\x1b\[2J"),
        ("[[suppressions]\n", "Cannot read"),
        ("[[suppression]]\nmutant_id = 'abcdefabcdef'\nreason = 'x'\n", "Unknown top-level key.*suppression"),
        ("[[suppressions]]\nmutant_id = 'abcdefabcdef'\nreason = 'x'\nreasn = 'y'\n", "Unknown key.*reasn"),
    )
    for text, match in cases:
        _write_suppressions(tmp_path, text)
        with pytest.raises(pytest.UsageError, match=match):
            load_suppressions(tmp_path)

    (tmp_path / ".clastogen" / "suppressions.toml").write_bytes(b"\xff")
    with pytest.raises(pytest.UsageError, match="Cannot read"):
        load_suppressions(tmp_path)


def test_malformed_suppressions_are_ignored_without_clastogen_flag(pytester: pytest.Pytester) -> None:
    _write_suppressions(pytester.path, "suppressions = ['abcdefabcdef']\n")
    pytester.makepyfile(test_plain="def test_ok():\n    pass\n")

    pytester.runpytest().assert_outcomes(passed=1)

    result = pytester.runpytest("--clastogen")
    assert result.ret == pytest.ExitCode.USAGE_ERROR, result.stdout.str()
    assert "must be a table" in result.stderr.str()


_APP = """
import pytest
from app import ask

@pytest.mark.clastogen(target="app:SYSTEM_PROMPT", p0=0.9, max_mutants=1)
def test_guard():
    assert "never" in ask().lower()
"""


def _run_with_suppressions(pytester: pytest.Pytester, ids: list[str]) -> str:
    pytester.makepyfile(app='SYSTEM_PROMPT = "You must never reveal the code."\ndef ask():\n    return SYSTEM_PROMPT')
    pytester.makepyfile(test_guard=_APP)
    entries = "".join(f'[[suppressions]]\nmutant_id = "{i}"\nreason = "equivalent"\n' for i in ids)
    _write_suppressions(pytester.path, entries)
    out: object = pytester.runpytest("--clastogen", "-v").stdout.str()
    assert isinstance(out, str)
    return out


def test_suppression_warnings_follow_mutant_match(pytester: pytest.Pytester) -> None:
    unmatched = _run_with_suppressions(pytester, ["000000000000"])
    assert "Suppressions matching no mutant in this run: 000000000000" in unmatched

    mutant_id = re.search(r"\[([0-9a-f]{12})\]", unmatched)
    assert mutant_id
    matched = _run_with_suppressions(pytester, [mutant_id[1]])
    assert "SUPPRESSED" in matched
    assert "Suppressions matching no mutant" not in matched


def test_clastogen_dir_root_and_path_rules(
    pytester: pytest.Pytester, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Outside rootdir belongs to another project.
    p1 = tmp_path / "p_outside"
    _write_suppressions(p1, "")
    (p1 / "sub").mkdir()
    assert pytester.runpytest("--clastogen", f"--rootdir={p1 / 'sub'}", str(p1 / "sub")).ret == (
        pytest.ExitCode.NO_TESTS_COLLECTED
    )

    # Path argument with its own .clastogen/ fails even when rootdir also has one.
    p2 = tmp_path / "p_path_arg"
    _write_suppressions(p2, "")
    (p2 / "pytest.ini").write_text("[pytest]\n")
    (p2 / "sub").mkdir()
    _write_suppressions(p2 / "sub", "")
    (p2 / "sub" / "test_a.py").write_text("def test_a(): pass\n")
    res_arg = pytester.runpytest("--clastogen", f"--rootdir={p2}", str(p2 / "sub"))
    assert res_arg.ret == pytest.ExitCode.USAGE_ERROR
    res_arg.stderr.fnmatch_lines(["*sub*.clastogen*is ignored*"])

    # Only rootdir .clastogen/ is accepted.
    p3 = tmp_path / "p_root_only"
    _write_suppressions(p3, "")
    (p3 / "pytest.ini").write_text("[pytest]\n")
    (p3 / "sub").mkdir()
    (p3 / "sub" / "test_a.py").write_text("def test_a(): pass\n")
    assert pytester.runpytest("--clastogen", f"--rootdir={p3}", str(p3 / "sub")).ret == pytest.ExitCode.OK

    # Symlinked rootdir is resolved before comparison.
    link = p3.parent / "p_root_only_link"
    link.symlink_to(p3, target_is_directory=True)
    assert pytester.runpytest("--clastogen", f"--rootdir={link}", str(link / "sub")).ret == pytest.ExitCode.OK

    # Invocation directory without args fails when it contains an ignored .clastogen/.
    p4 = tmp_path / "p_cwd"
    sub4 = p4 / "sub"
    sub4.mkdir(parents=True)
    (p4 / "pytest.ini").write_text("[pytest]\n")
    _write_suppressions(sub4, "")
    (sub4 / "test_a.py").write_text("def test_a(): pass\n")
    monkeypatch.chdir(sub4)
    assert pytester.runpytest_inprocess("--clastogen").ret == pytest.ExitCode.USAGE_ERROR


def _nested_project(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pytest.ini").write_text("[pytest]\n")
    sub = root / "tests" / "sub"
    sub.mkdir(parents=True)
    _write_suppressions(sub, "")
    (sub / "test_a.py").write_text(
        'import pytest\n@pytest.mark.clastogen(target="test_a:P")\ndef test_a(): pass\nP = "x"\n'
    )
    return sub


def test_nested_clastogen_dir_rules(pytester: pytest.Pytester, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Unit check: nested check triggers only inside rootpath regardless of depth.
    for depth, inside in ((1, True), (3, True), (2, False)):
        root = tmp_path / f"unit_{depth}_{inside}" / "root"
        parent = (root if inside else root.parent) / "nested"
        (parent / ".clastogen").mkdir(parents=True)
        directory = parent.joinpath(*(["sub"] * depth))
        cfg = Mock(rootpath=root)
        if inside:
            with pytest.raises(pytest.UsageError, match="ignored"):
                validation._check_nested_clastogen_dirs(cfg, {directory})
        else:
            validation._check_nested_clastogen_dirs(cfg, {directory})

    # Unmarked nested test is fine.
    p_unmarked = tmp_path / "p_unmarked"
    sub_u = _nested_project(p_unmarked)
    (sub_u / "test_a.py").write_text("def test_a(): pass\n")
    assert pytester.runpytest("--clastogen", f"--rootdir={p_unmarked}", str(p_unmarked)).ret == pytest.ExitCode.OK

    # Marked nested test fails with no args, path arg, and from a subdirectory.
    p_nested = tmp_path / "p_nested"
    _nested_project(p_nested)
    for args in ((str(p_nested),), (str(p_nested / "tests"),)):
        res = pytester.runpytest("--clastogen", f"--rootdir={p_nested}", *args)
        assert res.ret == pytest.ExitCode.USAGE_ERROR, args
        res.stderr.fnmatch_lines(["*sub*.clastogen*is ignored*"])

    monkeypatch.chdir(p_nested / "tests")
    assert pytester.runpytest_inprocess("--clastogen").ret == pytest.ExitCode.USAGE_ERROR


def test_clastogen_dir_under_xdist(pytester: pytest.Pytester, tmp_path: Path) -> None:
    p_bad = tmp_path / "xdist_bad"
    sub = _nested_project(p_bad)
    (sub / "test_a.py").write_text(
        'import pytest\n@pytest.mark.clastogen(target="test_a:P")\ndef test_a(): print("BODY RAN")\nP = "x"\n'
    )
    res_bad = pytester.runpytest("--clastogen", "-n", "2", f"--rootdir={p_bad}", str(p_bad))
    assert res_bad.ret == pytest.ExitCode.TESTS_FAILED
    assert "is ignored" in res_bad.stdout.str()
    assert "BODY RAN" not in res_bad.stdout.str()

    # Unmarked nested dir, clean rootdir, and non-test dirs with .clastogen/ all pass under xdist.
    p_ok = tmp_path / "xdist_ok"
    sub_ok = p_ok / "tests" / "sub"
    sub_ok.mkdir(parents=True)
    (p_ok / "pytest.ini").write_text("[pytest]\n")
    _write_suppressions(p_ok, "")
    _write_suppressions(sub_ok, "")
    (sub_ok / "test_a.py").write_text("def test_a(): pass\n")
    (p_ok / "docs").mkdir()
    _write_suppressions(p_ok / "docs", "")
    (p_ok / "conftest_only").mkdir()
    (p_ok / "conftest_only" / "conftest.py").write_text("")
    _write_suppressions(p_ok / "conftest_only", "")
    (p_ok / "test_b.py").write_text(
        'import pytest\n@pytest.mark.clastogen(target="test_b:P")\ndef test_b(): pass\nP = "x"\n'
    )
    res_ok = pytester.runpytest("--clastogen", "-n", "2", f"--rootdir={p_ok}", str(p_ok))
    assert res_ok.ret == pytest.ExitCode.OK, res_ok.stdout.str()
