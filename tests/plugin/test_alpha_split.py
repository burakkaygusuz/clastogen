from __future__ import annotations

import json
from collections.abc import Mapping

import pytest

from tests.plugin.helpers import AGENT, STRONG, WEAK

PROBE = """
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, oracle_samples=20)
def test_probe():
    assert agent.PROMPT
"""

FAILING_WEAK = WEAK.replace("assert agent.PROMPT", "assert not agent.PROMPT")


def _tests_per_target(pytester: pytest.Pytester, out_name: str, *args: str) -> dict[str, int]:
    json_out = pytester.path / out_name
    pytester.runpytest_subprocess("--clastogen", f"--clastogen-json={json_out}", *args)
    raw: object = json.loads(json_out.read_text(encoding="utf-8"))["tests_per_target"]
    assert isinstance(raw, dict)
    out: dict[str, int] = {}
    for k, v in raw.items():
        assert isinstance(k, str)
        assert isinstance(v, int)
        out[k] = v
    return out


@pytest.fixture
def suite(pytester: pytest.Pytester, subprocess_env: None) -> pytest.Pytester:
    pytester.makepyfile(agent=AGENT, test_a_strong=STRONG, test_b_weak=WEAK, test_c_probe=PROBE)
    return pytester


def test_t_counts_marked_tests_excluding_probes_and_deselected(suite: pytest.Pytester) -> None:
    assert _tests_per_target(suite, "all.json") == {"agent:PROMPT": 2}
    assert _tests_per_target(suite, "k.json", "-k", "strong") == {"agent:PROMPT": 1}


def test_t_counts_only_the_last_failed_tests_with_lf(pytester: pytest.Pytester, subprocess_env: None) -> None:
    pytester.makepyfile(agent=AGENT, test_a_strong=STRONG, test_b_weak=FAILING_WEAK)
    pytester.runpytest_subprocess()
    assert _tests_per_target(pytester, "lf.json", "--lf") == {"agent:PROMPT": 1}


def test_xdist_alpha_split_and_verdict_parity(suite: pytest.Pytester) -> None:
    serial_out = suite.path / "serial.json"
    parallel_out = suite.path / "parallel.json"
    each_out = suite.path / "each.json"

    r_serial = suite.runpytest_subprocess("--clastogen", f"--clastogen-json={serial_out}")
    r_parallel = suite.runpytest_subprocess(
        "--clastogen", f"--clastogen-json={parallel_out}", "-n", "2", "--dist", "loadfile"
    )
    r_each = suite.runpytest_subprocess("--clastogen", f"--clastogen-json={each_out}", "-n", "2", "--dist", "each")
    assert r_serial.ret == r_parallel.ret == r_each.ret == pytest.ExitCode.OK

    serial = json.loads(serial_out.read_text(encoding="utf-8"))
    parallel = json.loads(parallel_out.read_text(encoding="utf-8"))
    each = json.loads(each_out.read_text(encoding="utf-8"))

    assert parallel["tests_per_target"] == {"agent:PROMPT": 2}
    assert each["tests_per_target"] == {"agent:PROMPT": 4}

    def verdicts(data: Mapping[str, list[dict[str, str]]]) -> dict[str, str]:
        return {r["mutant_id"]: r["status"] for r in data["results"]}

    assert verdicts(parallel) == verdicts(serial)
    assert {b["test_id"].split("::")[-1] for b in parallel["baselines"]} == {"test_strong", "test_weak"}
    assert parallel["constraint_coverage"] == serial["constraint_coverage"]
    assert serial["unmutated_sentences"] == [{"target": "agent:PROMPT", "sentence": "Keep the tone warm and friendly."}]
    assert parallel["unmutated_sentences"] == serial["unmutated_sentences"]
    assert parallel["by_operator"] == serial["by_operator"]
    assert parallel["mutation_score"] == serial["mutation_score"] == 100.0
    assert serial["calls"] < parallel["calls"]


def test_a_bad_target_fails_its_test_and_not_the_session_under_xdist(
    pytester: pytest.Pytester, subprocess_env: None
) -> None:
    pytester.makepyfile(test_bad=STRONG.replace("agent:PROMPT", "agent:MISSING"), test_good=WEAK, agent=AGENT)
    result = pytester.runpytest_subprocess("--clastogen", "-n", "2")
    result.stdout.fnmatch_lines(["*Failed to resolve target*"])
    assert "INTERNALERROR" not in result.stdout.str() + result.stderr.str()
