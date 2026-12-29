"""Run the benchmark coordinator offline, including interrupted and failed runs."""

import json
import subprocess
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from benchmarks.support_desk import pi_client


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks/support_desk"))
    from benchmarks.support_desk import run

    monkeypatch.setattr(run, "RESULTS", tmp_path / "study")
    monkeypatch.setattr(run, "REPEATS", 1)
    monkeypatch.setattr(
        run.pi_client,
        "provenance",
        lambda: dict.fromkeys(["git_commit", "model", "pi", "clastogen", "date"], "offline"),
    )
    monkeypatch.setattr(run.pi_client, "run_group", Mock(side_effect=AssertionError("unexpected invocation")))
    monkeypatch.setattr(run.oracle, "label_all", Mock(side_effect=AssertionError("unexpected probe")))
    return run


def test_previous_study_and_missing_runs_guards(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study.RESULTS.mkdir()
    oracle = study.RESULTS / "oracle.json"
    oracle.write_text("previous")
    with pytest.raises(RuntimeError, match="BENCHMARK_RESULTS"):
        study.main()
    assert oracle.read_text() == "previous"

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks/support_desk"))
    from benchmarks.support_desk import rules

    assert rules.rule_rows([]) == []

    rules_dir = tmp_path / "rules"
    rules_dir.mkdir()
    monkeypatch.setattr(rules, "RESULTS", rules_dir)
    summary_json = rules_dir / "summary.json"
    summary_md = rules_dir / "summary.md"
    summary_json.write_text('{"provenance": {"clastogen": "0.8.0", "git_commit": "abcdef123"}}\n', encoding="utf-8")
    summary_md.write_text("existing summary\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match=r"run_\*\.json"):
        rules.main()
    assert summary_json.read_text(encoding="utf-8").startswith('{"provenance":')
    assert summary_md.read_text(encoding="utf-8") == "existing summary\n"


def test_only_complete_runs_can_start_probes(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_write_atomic = study.pi_client.write_atomic

    for case in ("failed", "missing", "invalid", "partial", "duplicate", "success"):
        monkeypatch.setattr(study, "RESULTS", tmp_path / case)
        study.oracle.label_all.reset_mock(side_effect=True)
        study.pi_client.run_group.reset_mock(side_effect=True)

        def simulate(command: list[str], mode: str = case, **kwargs: object) -> subprocess.CompletedProcess[str]:
            path = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("--clastogen-json=")))
            mutants = study.PromptMutator(study.oracle.TARGET).generate_mutants(
                study.support_agent.SYSTEM_PROMPT, study.MAX_MUTANTS
            )
            rows = [{"mutant_id": m.id, "description": m.description, "status": "KILLED"} for m in mutants]
            if mode == "duplicate":
                rows[-1] = rows[0]
            if mode == "partial":
                rows.pop()
            report = {
                "results": rows,
                "calls": 100,
                "mutation_score": 100,
                "constraint_coverage": {"percent": 100},
                "baselines": [{"noisy": False}],
            }
            if mode != "missing":
                path.write_text("{" if mode == "invalid" else json.dumps(report), encoding="utf-8")
            return subprocess.CompletedProcess(command, int(mode == "failed"))

        study.pi_client.run_group.side_effect = simulate
        if case != "success":
            with pytest.raises(RuntimeError, match="run 1"):
                study.main()
            study.oracle.label_all.assert_not_called()
            assert not (study.RESULTS / "run_01.json").exists()
            continue

        written: list[str] = []

        def record_write(path: Path, content: str, log: list[str] = written) -> None:
            log.append(path.name)
            real_write_atomic(path, content)

        with monkeypatch.context() as mp:
            mp.setattr(study.pi_client, "write_atomic", record_write)
            study.oracle.label_all.side_effect = lambda mutants: {m.id: True for m in mutants}
            study.main()

        assert study.oracle.label_all.call_count == study.LABELLINGS
        assert (study.RESULTS / "run_01.json").is_file()
        assert not (study.RESULTS / "run_01.pending").exists()
        assert json.loads((study.RESULTS / "summary.json").read_text())["runs"] == 1
        assert written == ["oracle.json", "summary.json", "summary.md"]
        assert not list(study.RESULTS.glob("*.tmp"))
        assert not list(study.RESULTS.glob("*.pending"))


def test_write_atomic_replace_and_error_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "summary.json"
    target.write_text("old", encoding="utf-8")
    pi_client.write_atomic(target, "new")
    assert target.read_text(encoding="utf-8") == "new"
    assert list(tmp_path.iterdir()) == [target]

    monkeypatch.setattr(Path, "replace", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        pi_client.write_atomic(target, "partial")
    assert target.read_text(encoding="utf-8") == "new"
    assert list(tmp_path.iterdir()) == [target]
