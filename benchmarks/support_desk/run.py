"""Runs the support-desk case study: REPEATS clastogen runs and LABELLINGS independent oracle checks of the same mutants.

Results go to results/<model>/. oracle.json and summary.* are committed; the raw runs (run_NN.*) are git-ignored.
Every clastogen run is a separate serial `pytest --clastogen` process, so the Calls line is not inflated by
workers that cannot see each other's kills. A run costs real LLM calls; each study needs a new results directory.

    PYTHONPATH=src:benchmarks/support_desk uv run python benchmarks/support_desk/run.py
"""

import json
import statistics
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event
from typing import TypedDict

import oracle
import pi_client
import support_agent
from test_suite import pytestmark

from clastogen import Mutant, PromptMutator, compute_wilson_interval
from clastogen.reporting.scoring import MEASURED


class Spread(TypedDict):
    mean: float
    min: float
    max: float


class MutantAggregate(TypedDict):
    description: str
    killed: int
    runs: int
    wilson95: list[float]
    oracle_labels: list[bool | None]
    quadrant: str


class StudyProvenance(pi_client.Provenance):
    repeats: int


class ConstraintCoverage(TypedDict):
    percent: float


class RunResult(TypedDict):
    mutant_id: str
    description: str
    status: str


class RunBaseline(TypedDict):
    noisy: bool


class RunReport(TypedDict):
    results: list[RunResult]
    mutation_score: float
    constraint_coverage: ConstraintCoverage
    calls: int
    baselines: list[RunBaseline]


class StudySummary(TypedDict):
    runs: int
    score: Spread
    constraint_coverage_percent: Spread
    calls: Spread
    noisy_baselines: int
    quadrants: dict[str, int]
    mutants: dict[str, MutantAggregate]


HERE = Path(__file__).resolve().parent
RESULTS = pi_client.RESULTS
MAX_MUTANTS = pytestmark.kwargs["max_mutants"]
REPEATS = 5
LABELLINGS = 3
WORKERS = 4
RUN_TIMEOUT = 3 * 3600


def run_once(repeat: int, expected: set[str], cancelled: Event | None = None) -> RunReport:
    """Only a successful subprocess with a complete report can contribute to this study."""
    out = RESULTS / f"run_{repeat:02d}.json"
    pending = out.with_suffix(".pending")
    log = RESULTS / f"run_{repeat:02d}.log"
    with log.open("x") as f:
        proc = pi_client.run_group(
            [
                sys.executable,
                "-m",
                "pytest",
                "--clastogen",
                f"--clastogen-json={pending}",
                "-p",
                "no:cacheprovider",
                str(HERE / "test_suite.py"),
            ],
            timeout=RUN_TIMEOUT,
            stdout=f,
            stderr=subprocess.STDOUT,
            worker=True,
            cancelled=cancelled,
        )
    if proc.returncode:
        raise RuntimeError(f"run {repeat} failed (exit {proc.returncode}). See {log}")
    try:
        report = json.loads(pending.read_text(encoding="utf-8"))
        rows = report["results"]
        percentages = (report["mutation_score"], report["constraint_coverage"]["percent"])
        calls = report["calls"]
        baselines = report["baselines"]
        complete = (
            isinstance(rows, list)
            and len(rows) == len(expected)
            and {row["mutant_id"] for row in rows} == expected
            and all(row["status"] in MEASURED and isinstance(row["description"], str) for row in rows)
            and all(isinstance(p, int | float) and not isinstance(p, bool) and 0 <= p <= 100 for p in percentages)
            and type(calls) is int
            and calls >= 0
            and isinstance(baselines, list)
            and all(isinstance(b["noisy"], bool) for b in baselines)
        )
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Invalid report for run {repeat}. See {log}") from exc
    if not complete:
        raise RuntimeError(f"Incomplete report for run {repeat}. See {log}")
    pending.replace(out)
    return report


def run_study(expected: set[str]) -> list[RunReport]:
    cancelled = Event()
    with ThreadPoolExecutor(WORKERS) as pool:
        futures: list[Future[RunReport]] = []
        try:
            futures.extend(pool.submit(run_once, repeat, expected, cancelled) for repeat in range(1, REPEATS + 1))
            for future in as_completed(futures):
                future.result()
        except BaseException:
            cancelled.set()
            for future in futures:
                future.cancel()
            raise
    return [future.result() for future in futures]


def label_mutants(mutants: list[Mutant]) -> dict[str, list[bool | None]]:
    """Always measure the current study. Historical labels have no independent provenance."""
    labellings = [oracle.label_all(mutants) for _ in range(LABELLINGS)]
    labels = {m.id: [lab[m.id] for lab in labellings] for m in mutants}
    pi_client.write_atomic(RESULTS / "oracle.json", json.dumps(labels, indent=2) + "\n")
    return labels


def quadrant(killed: int, runs: int, labels: list[bool | None]) -> str:
    """The oracle's majority label against clastogen's verdict; a mutant the labellings disagree on is borderline."""
    if len(set(labels)) > 1:
        return "borderline"
    return oracle.quadrant(killed, runs, labels[0])


def aggregate(runs: list[RunReport], labels: dict[str, list[bool | None]]) -> StudySummary:
    verdicts: dict[str, list[str]] = {}
    descriptions: dict[str, str] = {}
    for run in runs:
        for r in run["results"]:
            verdicts.setdefault(r["mutant_id"], []).append(r["status"])
            descriptions[r["mutant_id"]] = r["description"]
    mutants: dict[str, MutantAggregate] = {}
    for mutant_id, statuses in verdicts.items():
        killed = statuses.count("KILLED")
        low, high = compute_wilson_interval(killed, len(statuses))
        mutants[mutant_id] = {
            "description": descriptions[mutant_id],
            "killed": killed,
            "runs": len(statuses),
            "wilson95": [round(low, 3), round(high, 3)],
            "oracle_labels": labels[mutant_id],
            "quadrant": quadrant(killed, len(statuses), labels[mutant_id]),
        }

    def spread(values: Sequence[float]) -> Spread:
        return {"mean": round(statistics.mean(values), 1), "min": round(min(values), 1), "max": round(max(values), 1)}

    return {
        "runs": len(runs),
        "score": spread([r["mutation_score"] for r in runs]),
        "constraint_coverage_percent": spread([r["constraint_coverage"]["percent"] for r in runs]),
        "calls": spread([r["calls"] for r in runs]),
        "noisy_baselines": sum(b["noisy"] for r in runs for b in r["baselines"]),
        "quadrants": dict(Counter(m["quadrant"] for m in mutants.values())),
        "mutants": mutants,
    }


def markdown(info: StudyProvenance, s: StudySummary) -> str:
    lines = [
        f"Model `{info['model']}` through pi {info['pi']}, clastogen {info['clastogen']}, "
        f"commit `{info['git_commit'][:9]}`, started {info['date']}.",
        "",
        f"{s['runs']} runs. Mutation Score {s['score']['mean']}% (min {s['score']['min']}, max {s['score']['max']}), "
        f"constraint coverage {s['constraint_coverage_percent']['mean']}%, "
        f"{s['calls']['mean']} calls per run, {s['noisy_baselines']} noisy baselines in all runs.",
        "",
        "Clastogen's verdict (killed in at least half of the runs) against the oracle: "
        + ", ".join(f"{n} {q}" for q, n in sorted(s["quadrants"].items()))
        + ".",
        "",
        "| Mutant | Killed in runs [Wilson 95%] | Oracle: behavior changed (3 labellings) | Result |",
        "| --- | --- | --- | --- |",
    ]
    for m in s["mutants"].values():
        changed = "/".join({True: "yes", False: "no", None: "-"}[label] for label in m["oracle_labels"])
        lines.append(
            f"| {m['description']} | {m['killed']}/{m['runs']} [{m['wilson95'][0]:.2f}, {m['wilson95'][1]:.2f}] "
            f"| {changed} | {m['quadrant']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    provenance: StudyProvenance = {**pi_client.provenance(), "repeats": REPEATS}
    mutants = list(PromptMutator(oracle.TARGET).generate_mutants(support_agent.SYSTEM_PROMPT, MAX_MUTANTS))
    expected = {m.id for m in mutants}
    try:
        RESULTS.mkdir(parents=True)
    except FileExistsError as exc:
        raise RuntimeError(f"{RESULTS} already exists. Set BENCHMARK_RESULTS to a new directory.") from exc
    runs = run_study(expected)
    summary = aggregate(runs, label_mutants(mutants))
    document = {"provenance": provenance, **summary}
    summary_md = markdown(provenance, summary)
    pi_client.write_atomic(RESULTS / "summary.json", json.dumps(document, indent=2) + "\n")
    pi_client.write_atomic(RESULTS / "summary.md", summary_md)
    print(summary_md)


if __name__ == "__main__":
    main()
