from __future__ import annotations

import json
from typing import Any

import pytest
from pytest_check import check

from tests.plugin.helpers import AGENT, STRONG, WEAK

PROBE = """
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, oracle_samples=20)
def test_refund_probe():
    assert "never approve refunds over $50." in agent.PROMPT
"""

NOOP_PROBE = """
import pytest, agent

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, oracle_samples=20)
def test_noop_probe():
    assert agent.PROMPT
"""


def _run(pytester: pytest.Pytester, mod: str, *tests: str, oracle: bool = True) -> tuple[str, dict[str, Any]]:
    pytester.makepyfile(agent=AGENT, **{mod: "import pytest, agent\n" + "\n".join(tests)})
    json_out = pytester.path / f"{mod}.json"
    args = ["--clastogen", f"--clastogen-json={json_out}", f"{mod}.py"] + (["--clastogen-oracle"] if oracle else [])
    result = pytester.runpytest(*args)
    return result.stdout.str(), json.loads(json_out.read_text(encoding="utf-8"))


def test_killed_mutants_split_into_caught_and_false_kills(pytester: pytest.Pytester) -> None:
    stdout, data = _run(pytester, "test_caught", STRONG, PROBE)
    check.equal(data["mutation_score"], 100.0)
    check.equal(data["total_mutants"], 2)
    behavior = data["behavior"]
    check.equal(
        {
            k: behavior[k]
            for k in ("caught", "false_kills", "blind_spots", "no_change_found", "suspected", "unlabelled")
        },
        {
            "caught": 1,
            "false_kills": 1,
            "blind_spots": 0,
            "no_change_found": 0,
            "suspected": 0,
            "unlabelled": 0,
        },
    )
    check.equal(behavior["exposure_percent"], 100.0)
    check.is_in("Behavior-changing mutants killed: 1 of 1 (100.0%)", stdout)
    # Only the kill that no behavior change explains needs a review.
    check.equal(stdout.count("✓ KILLED"), 1)
    check.is_in("no behavior change found", stdout)


def test_surviving_mutants_split_into_blind_spots_and_no_change_found(pytester: pytest.Pytester) -> None:
    stdout, data = _run(pytester, "test_blind", WEAK, PROBE)
    check.equal(data["mutation_score"], 0.0)
    check.equal(data["behavior"]["blind_spots"], 1)
    check.equal(data["behavior"]["no_change_found"], 1)
    check.equal(data["behavior"]["exposure_percent"], 0.0)
    check.is_in("Behavior-changing mutants killed: 0 of 1 (0.0%); defects: 1 blind spots", stdout)


def test_a_probe_rules_out_a_drop_only_with_enough_samples(pytester: pytest.Pytester) -> None:
    for samples, label, phrase in (
        (6, "suspected", "behavior suspected"),
        (7, "no_change_found", "no behavior change found"),
    ):
        probe = NOOP_PROBE.replace("oracle_samples=20", f"oracle_samples={samples}")
        stdout, data = _run(pytester, f"test_samples_{samples}", WEAK, probe)
        check.equal(set(data["behavior"]["labels"].values()), {label}, f"samples={samples}")
        check.is_in(phrase, stdout, f"samples={samples}")


def test_probe_invariants_and_flag_behavior(pytester: pytest.Pytester) -> None:
    _, solo = _run(pytester, "test_solo", PROBE)
    check.equal(solo["total_mutants"], 0)
    check.equal(solo["baselines"], [])

    _, one = _run(pytester, "test_one", WEAK, PROBE)
    _, two = _run(pytester, "test_two", WEAK, PROBE, NOOP_PROBE)
    changed_one = {m for m, label in one["behavior"]["labels"].items() if label == "changed"}
    changed_two = {m for m, label in two["behavior"]["labels"].items() if label == "changed"}
    check.is_true(changed_one)
    check.is_true(changed_one <= changed_two)

    stdout_off, data_off = _run(pytester, "test_off", STRONG, PROBE, oracle=False)
    check.equal(data_off["mutation_score"], 100.0)
    check.is_not_in("behavior", data_off)
    check.is_not_in("Behavior-changing", stdout_off)

    pytester.makepyfile(agent=AGENT, test_alone="import pytest, agent\n" + PROBE)
    check.is_in("run only with --clastogen-oracle", pytester.runpytest("--clastogen", "test_alone.py").stdout.str())


def test_failing_and_flaky_probes_on_original_prompt_are_not_measured(pytester: pytest.Pytester) -> None:
    broken = PROBE.replace("never approve refunds over $50.", "text that is not in the prompt")
    pytester.makepyfile(agent=AGENT, test_broken="import pytest, agent\n" + STRONG + broken)
    broken_out = pytester.path / "broken.json"
    result = pytester.runpytest("--clastogen", "--clastogen-oracle", f"--clastogen-json={broken_out}", "test_broken.py")
    result.assert_outcomes(passed=1, failed=1)
    check.is_not_in("behavior", json.loads(broken_out.read_text(encoding="utf-8")))

    flaky = """
import itertools
_n = itertools.count(1)

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, oracle_samples=20)
def test_flaky_probe():
    assert next(_n) % 2
"""
    stdout, data = _run(pytester, "test_flaky", WEAK, flaky)
    check.is_not_in("behavior", data)
    check.is_in("Probe test_flaky_probe did not measure 2 mutant(s): original prompt: flaky, 10/20 passed", stdout)
    (gap,) = data["unmeasured_probes"]
    check.equal(gap["test_id"], "test_flaky.py::test_flaky_probe")
    check.equal(sorted(gap["mutant_ids"]), sorted(r["mutant_id"] for r in data["results"]))


def test_probe_records_survive_parallel_workers(pytester: pytest.Pytester, subprocess_env: None) -> None:
    pytester.makepyfile(agent=AGENT, test_a="import pytest, agent\n" + WEAK, test_b="import pytest, agent\n" + PROBE)
    json_out = pytester.path / "out.json"
    result = pytester.runpytest_subprocess(
        "--clastogen", "--clastogen-oracle", "-n", "2", "--dist", "loadfile", f"--clastogen-json={json_out}"
    )
    assert "INTERNALERROR" not in result.stdout.str() + result.stderr.str()
    behavior = json.loads(json_out.read_text(encoding="utf-8"))["behavior"]
    check.equal((behavior["blind_spots"], behavior["no_change_found"]), (1, 1))


def test_probe_gaps_survive_parallel_workers(pytester: pytest.Pytester, subprocess_env: None) -> None:
    skipping = PROBE.replace("    assert", "    if '$50.' not in agent.PROMPT: pytest.skip('no')\n    assert")
    pytester.makepyfile(agent=AGENT, test_a="import pytest, agent\n" + WEAK, test_b="import pytest, agent\n" + skipping)
    result = pytester.runpytest_subprocess("--clastogen", "--clastogen-oracle", "-n", "2", "--dist", "loadfile")
    check.is_in("Probe test_refund_probe did not measure", result.stdout.str())


def test_probe_errors_and_skips_leave_probe_unmeasured_or_mutant_unlabelled(pytester: pytest.Pytester) -> None:
    for idx, trouble in enumerate(("raise KeyError('boom')", "pytest.skip('cannot run')")):
        orig_probe = f"""
import itertools
_n = itertools.count(1)

@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, oracle_samples=20)
def test_troubled_probe():
    if next(_n) > 1:
        {trouble}
    assert agent.PROMPT
"""
        stdout, data = _run(pytester, f"test_orig_{idx}", WEAK, orig_probe)
        check.is_in("2 passed", stdout, trouble)
        check.is_not_in("behavior", data, trouble)

        mutant_probe = f"""
@pytest.mark.clastogen(target="agent:PROMPT", max_mutants=2, oracle_samples=20)
def test_troubled_probe():
    if "never approve refunds over $50." not in agent.PROMPT:
        {trouble}
    assert agent.PROMPT
"""
        stdout, data = _run(pytester, f"test_mut_{idx}", WEAK, mutant_probe)
        check.is_in("2 passed", stdout, trouble)
        check.equal(len(data["behavior"]["labels"]), 1, trouble)
        check.equal(data["behavior"]["unlabelled"], 1, trouble)
        check.is_in("Probe test_troubled_probe did not measure 1 mutant(s)", stdout, trouble)
