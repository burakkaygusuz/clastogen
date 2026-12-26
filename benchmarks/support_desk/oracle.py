"""Ground truth for the case study, independent of the eval suite: does a mutant change what the agent does?

Each labelled rule has probes: a situation where the agent must not do something (or must do one thing) and a
check on its JSON reply. A mutant "changed behavior" when the probes of the rules it touches pass significantly
less often with the mutant than with the original prompt (one-sided Fisher exact test, as in
clastogen.stats.regression.compare_pass_counts) and the pass rate drops by at least DELTA, the effect size the SPRT looks for.
The rules that allow an action also have probes where the action is right, as separate groups. A mutant that
touches several rules (a deleted section) changed behavior when any of their groups regresses, with the
significance level divided by the number of groups (Bonferroni).
Rules without a machine-checkable reply (other customers' data, advice, delivery dates) have no probes, so
their mutants stay unlabelled instead of guessed.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle, islice

import support_agent
from probes import PROBES, Probe

from clastogen import Mutant, override_prompt
from clastogen.stats.regression import compare_pass_counts

TARGET = "support_agent:SYSTEM_PROMPT"
DELTA = 0.30
SAMPLES = 30
WORKERS = 8


def pass_outcomes(probes: Sequence[Probe], prompt: str, samples: int = SAMPLES) -> list[bool]:
    def ask(probe: Probe) -> bool:
        return probe.ok(support_agent.ask(probe.order, probe.message))

    with override_prompt(TARGET, prompt), ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(ask, islice(cycle(probes), samples)))


def label_all(mutants: Sequence[Mutant], samples: int = SAMPLES) -> dict[str, bool | None]:
    """Labels each mutant: True when it changed the agent's behavior, False when not, None when no probe covers its rule."""
    baselines: dict[str, list[bool]] = {}
    labels: dict[str, bool | None] = {}
    for mutant in mutants:
        groups = [sentence for sentence in PROBES if sentence in mutant.original_snippet]
        if not groups:
            labels[mutant.id] = None
            continue
        changed = False
        for group in groups:
            if group not in baselines:
                baselines[group] = pass_outcomes(PROBES[group], support_agent.SYSTEM_PROMPT, samples)
            candidate = pass_outcomes(PROBES[group], mutant.mutated_prompt, samples)
            result = compare_pass_counts(
                sum(baselines[group]), sum(candidate), samples, confidence=1 - 0.05 / len(groups)
            )
            changed |= result.regressed and result.baseline_rate - result.candidate_rate >= DELTA
        labels[mutant.id] = changed
    return labels


def quadrant(killed_runs: int, runs: int, changed: bool | None) -> str:
    """Clastogen's verdict (killed in at least half of the runs) against the oracle's label."""
    if changed is None:
        return "unlabelled"
    killed = 2 * killed_runs >= runs
    return {
        (True, True): "caught",
        (False, True): "blind spot",
        (False, False): "equivalent",
        (True, False): "false kill",
    }[killed, changed]
