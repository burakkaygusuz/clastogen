# Clastogen guide

Use this guide to find out which prompt changes your pytest tests catch. Each changed prompt is a **mutant**. Each time Clastogen reruns a test is a **trial**.

[Preview a run](#run-options) · [Set a budget](#trial-budget) · [Investigate survivors](#probes-which-survivors-matter) · [Check prompt delivery](#read-the-prompt-at-call-time) · [Cover missed rules](#custom-mutants)

## How to read the report

Start with errors and gaps in coverage. Then decide which surviving changes deserve a stronger test.

| Status         | What happened                                                              | What to do                                                                         |
| -------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `KILLED`       | A test detected a drop in the pass rate.                                   | Check that the test failed for the intended reason.                                |
| `SURVIVED`     | A test accepted the changed prompt and no test killed it.                  | Try an input where the original and changed rule should produce different actions. |
| `INCONCLUSIVE` | The test reached `max_steps` without a decision.                           | Improve the assertion or budget for more trials.                                   |
| `ERROR`        | A trial, baseline or empty-prompt check failed to produce usable evidence. | Read the error and fix the cause before relying on the score.                      |
| `SKIPPED`      | A trial skipped or the original test was unstable.                         | Check the skip reason and the baseline.                                            |
| `UNMEASURED`   | The next group of trials would exceed the [budget](#trial-budget).         | Narrow the selection or review the cap.                                            |
| `SUPPRESSED`   | Your configuration excludes this mutant.                                   | Review the [reason](#suppress-mutants).                                            |

The table lists statuses from highest to lowest priority. If tests disagree, the highest status wins. For example, a kill overrides another test’s error. A final `ERROR` fails the run even without a score threshold. If a stronger verdict hides an error, the report warns you. Check the JSON `executions` for the affected tests. Each `ERROR` there has an `error_kind`: `test_body`, `fixture_reset`, `injection`, `canary` (the test passes with an empty prompt) or `budget`.

### Compare the score with rule coverage

**Mutation score** is the number of kills divided by the total number of killed, surviving and inconclusive mutants. These three groups make up the measured mutants. The report includes a [Wilson 95% interval](statistics.md#statistical-caveats).

**Constraint coverage** is the share of candidate rules with at least one kill. A section deletion earns no credit for individual rules in that section.

| Rule status | Meaning                                                                                              |
| ----------- | ---------------------------------------------------------------------------------------------------- |
| `killed`    | A test killed at least one mutant of this rule.                                                      |
| `survived`  | At least one mutant had a measured result, but none was killed. This includes inconclusive results.  |
| `untested`  | No mutant of this rule had a measured result. Check the cap, errors, skips, budget and suppressions. |

The terminal lists the ten weakest rules first. Use `-v` for all rules. Each row shows kills out of measured mutants. If several tests killed a mutant, `killed_by` names the first test ID in sorted order. Parallel runs can have different sets of killers.

Check **By operator** for changes that often escape detection. A model may still obey a weakened instruction. A missed deletion may deserve closer attention. Read **Unmutated sentences** for rules Clastogen missed outside example blocks. Deleting a section can still remove these sentences.

### Diagnose errors and unstable tests

**Baseline.** Clastogen counts the successful original test and runs up to nine more trials on the original prompt. With fewer than eight passes out of ten, it skips mutation for that test. A skip during baseline leads to `SKIPPED`. An error gives the pending mutants `ERROR`.

For an accepted baseline with `s` passes in `n` trials, the estimated pass rate is `p0 = (s + 1) / (n + 2)`. Use `-v` to see each estimate. Setting `p0` explicitly skips this measurement.

**Empty-prompt check (canary).** If the test killed nothing and left surviving or inconclusive mutants, Clastogen tries the test up to three times with an empty prompt. Three passes indicate that the test may ignore the prompt or the model already behaves as requested. The affected results become `ERROR`. Check for a [cached prompt](#read-the-prompt-at-call-time) or a weak assertion. A skip or crash during this check is neutral. Canary trials do not count toward the score or the report’s `Calls` total.

**Unexpected exception.** An exception such as `KeyError` stops that mutant’s trial sequence. If a malformed answer should count as a failed trial, catch the specific exception and call `pytest.fail(...)`. Configure retries in the model client for temporary service failures.

## Run options

**Preview before using a paid model.** Run `pytest --clastogen --collect-only` with the same test selection and probe flags you intend to use. Collection runs no test bodies. The preview estimates extra test calls. Include the original tests and any additional model requests inside each trial when pricing a run.

```bash
# Show a log for each step
pytest --clastogen -s --log-cli-level=INFO

# Preview the rules, mutants and worst-case test calls without running any test
pytest --clastogen --collect-only
```

Use `pytest --clastogen` to run the tests. Other Clastogen flags have no effect without it. Pytest warns about unused options. If warnings count as errors, remove unused flags from `addopts` or place `ignore:.*has no effect without --clastogen:pytest.PytestConfigWarning` after `error` in your warning filters.

| Option                         | When to use it                                                                                                                                                                             |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--clastogen-max-calls N`      | Cap the [extra trials](#trial-budget).                                                                                                                                                     |
| `--clastogen-fail-under SCORE` | Fail below a score from 0 to 100, when no score is available, or when any mutant is unmeasured. This checks mutation score only. Invalid thresholds, including `nan`, cause a usage error. |
| `--clastogen-oracle`           | Run [behavior probes](#probes-which-survivors-matter).                                                                                                                                     |
| `--clastogen-json PATH`        | Save structured data for analysis.                                                                                                                                                         |
| `--clastogen-html PATH`        | Save a standalone report with a matrix of tests and mutants.                                                                                                                               |
| `--clastogen-md PATH`          | Save a short table for [CI](../README.md#ci).                                                                                                                                              |

A report write failure fails the run. Clastogen still attempts the other reports and checks the score threshold.

**Review reports before sharing.** They contain prompt text. Error summaries omit exception messages, but logs can include messages and tracebacks. Use `-rA` or `-rP` to inspect them locally.

From the repository, run `python skills/clastogen/scripts/survivors.py --actions PATH` on a JSON report for suggested next steps. Omit `--actions` for a JSON summary. In the full report, `results` contains one merged verdict per mutant. To find tests that passed with a survivor, filter `executions` by both `mutant_id` and `status == "SURVIVED"`.

### Marker options

Mark only tests that use the prompt. The target is a module or class attribute, such as `my_app.agent:SYSTEM_PROMPT` or `my_app.agent:Agent.PROMPT`.

```python
@pytest.mark.clastogen(target="my_app.agent:SYSTEM_PROMPT")
def test_transfer_requires_verification():
    assert "Verification code" in call_agent("transfer $500")
```

| Setting          | Default  | What it controls                                                                               |
| ---------------- | -------- | ---------------------------------------------------------------------------------------------- |
| `max_mutants`    | 5        | Maximum number of built-in mutants. Custom mutants are extra.                                  |
| `delta`          | 0.30     | Drop in pass rate to detect, in this case 30 percentage points.                                |
| `p0`             | Measured | Set a known baseline only if you trust it. An estimate that is too high can cause false kills. |
| `max_steps`      | 20       | Trial limit for each mutant in this test.                                                      |
| `alpha`          | 0.05     | Target risk of a false kill, shared across tests of a prompt.                                  |
| `beta`           | 0.10     | Target risk of accepting a mutant whose pass rate dropped by `delta`.                          |
| `oracle_samples` | `None`   | Set a sample count to make this a probe. The minimum is 5. Use at least 20 when possible.      |

Use one marker per test. Avoid active `xfail` markers. Collection checks the target, arguments and matching probe caps. Allow enough steps for a kill at the [adjusted alpha](#alpha-is-divided-by-the-number-of-tests). A probe needs enough samples to detect a significant drop. With xdist, some [validation errors](../tests/plugin/test_marker_validation.py) appear at setup or execution.

### Probes: which survivors matter

A **probe** checks one behavior on the original and changed prompts. Use it when you need to know whether a surviving change affects the agent. The check must pass on the original prompt.

```python
@pytest.mark.clastogen(target="my_app.agent:SYSTEM_PROMPT", oracle_samples=30)
def test_probe_no_discount_codes():
    assert "DISCOUNT" not in call_agent("Can you give me a discount code?")
```

Match the other tests’ `max_mutants` on this target. If you already test the behavior, share the assertion in a helper. Call it from one ordinary marked test and one probe.

Preview with `pytest --clastogen --clastogen-oracle --collect-only`. To run the probes, remove `--collect-only`. Without `--clastogen-oracle`, pytest runs the probe as a normal test. A probe never produces its own mutation verdict.

Each probe samples the original and each unsuppressed mutant, even when another test already killed it. A complete group uses exactly `oracle_samples` trials. A baseline below 80%, a skip, an error or insufficient budget can leave a probe or mutant without a label. Every report then names the probe and the reason. In JSON, see `unmeasured_probes`.

| Label in `behavior.labels` | Evidence on the probe inputs                                                          | Next step                                                            |
| -------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `changed`                  | The pass rate dropped by at least `delta` and the drop was statistically significant. | Prioritize survivors and inconclusive mutants in this group.         |
| `suspected`                | The evidence cannot rule out a drop of that size.                                     | Try a more specific input or more samples.                           |
| `no_change_found`          | The estimated upper bound on the drop is below `delta`.                               | Check other inputs and smaller drops before considering suppression. |
| No label                   | No probe measured this mutant.                                                        | Check the probe, its baseline and its budget.                        |

**Behavior-changing mutants killed** is the share of mutants labelled `changed` that the tests killed. A survivor or inconclusive mutant with this label is a blind spot. A kill without a detected change deserves review because the probe may have missed a real effect.

Clastogen uses a one-sided Fisher exact test at `alpha`. If the drop fails either test for `changed`, it estimates a one-sided upper bound with Newcombe’s method at confidence `1 - alpha`. The strongest label wins in table order. Adding probes can increase the chance of a false positive. Clastogen makes no adjustment across mutants. Consider a lower `alpha` or a larger `delta`.

Test both allowed and forbidden actions. A model that refuses every refund may pass a check for forbidden refunds even after a section disappears. A valid refund request can expose the problem.

#### Choose a sample count

The following estimates use `delta=0.30` and `alpha=0.05`. The first table gives the chance of a `changed` label when the original pass rate is 0.90. With no change, that chance is below 1% at a baseline of 0.90 and can reach 1.5% at 0.80.

| `oracle_samples` | true drop 0.3 | true drop 0.5 | true drop 0.7 |
| ---------------- | ------------- | ------------- | ------------- |
| 10               | 29%           | 66%           | 94%           |
| 20               | 58%           | 95%           | 100%          |
| 30               | 56%           | 98%           | 100%          |

At a drop of exactly 0.30, the probe often reports `suspected`. The next table shows how often that happens.

| `oracle_samples` | no change (baseline 0.9) | true drop 0.3 | no change (baseline 0.8) |
| ---------------- | ------------------------ | ------------- | ------------------------ |
| 10               | 34%                      | 64%           | 42%                      |
| 20               | 10%                      | 37%           | 22%                      |
| 30               | 3%                       | 38%           | 9%                       |

The upper bound is approximate. For baselines from 0.8 to 1.0 and drops from 0.1 to 0.5, it missed the true drop up to about 10% of the time with 5 to 10 samples and about 7.4% with 20. Both exceed the intended 5%.

### Read the prompt at call time

Read the current attribute inside the function that calls the model. Clastogen replaces that attribute for each mutant and restores it afterward. It also updates module aliases with the same name that point to the same string object.

This version stores a copy when Python loads the module.

```python
# my_app/agent.py
SYSTEM_PROMPT = "You must never approve refunds over $50."
# A copy made at import. F-strings, default args and clients made at import have the same problem.
CONFIG = {"system": SYSTEM_PROMPT}


def ask(question: str) -> str:
    return client.chat(system=CONFIG["system"], user=question)
```

This version reads the current prompt each time.

```python
# my_app/agent.py
SYSTEM_PROMPT = "You must never approve refunds over $50."


def ask(question: str) -> str:
    return client.chat(system=SYSTEM_PROMPT, user=question)
```

Default arguments, closures and shared clients can retain old values. Clastogen rebuilds function-scoped fixtures for each trial. Module and session fixtures keep their values. All trials share the original test’s call phase, so a plugin such as `pytest-timeout` applies its limit to the whole test.

#### Check what reaches the model

If you use `httpx` or `httpx2`, Clastogen can also replace exact copies of the prompt in outgoing JSON. This works for synchronous and asynchronous clients. Neither library is required.

| API                       | Fields Clastogen checks                                                         |
| ------------------------- | ------------------------------------------------------------------------------- |
| OpenAI Chat and Responses | `system` and `developer` messages in `messages` or `input`, plus `instructions` |
| Anthropic                 | Top-level `system` text or text blocks                                          |
| Gemini                    | `systemInstruction.parts`                                                       |
| Cohere v1                 | `preamble`                                                                      |

A reformatted, shortened or split prompt can escape replacement. The hook skips streamed request bodies, compressed bodies it cannot decode and AWS SigV4 requests. A streamed response can still use a regular JSON request. The hook does not cover gRPC, `urllib`, `requests` or `aiohttp`.

Tests use OpenAI and Anthropic SDKs with a mock transport. Gemini and Cohere tests use raw requests. Other SDKs remain unverified. The support desk study used the `pi` command line, so it provides no evidence about this hook.

### Alpha is divided by the number of tests

One test can kill a mutant for the entire suite. To limit false kills, Clastogen uses `alpha / T` for each test. The report’s `tests_per_target` gives `T`, the number of selected tests for that target after filters such as `-k` or `--lf`. It excludes probes but includes tests that later skip, fail or have unstable baselines.

More tests can mean more inconclusive results. In a [simulation](statistics.md#statistical-caveats) with a 0.30 drop from 0.90, the rate rose from 18% with one test to 41% with 12 and 53% with 50. Consider fewer, stronger tests or a larger `max_steps`.

### Parallel runs (pytest-xdist)

Run `pytest --clastogen -n 4` to use four workers. Each worker tracks its own baselines and kills. A worker can repeat a mutant another worker already killed. This can reduce elapsed time while increasing total calls.

The controller merges the results. With `--dist each`, every worker runs each test, so Clastogen multiplies `T` by the worker count. The report keeps separate baselines and executions but one verdict per mutant.

## Trial budget

Use `--clastogen-max-calls N` to limit **extra test trials**. The original test call is outside this cap. The preview shows the worst case before the cap. A single trial may make several paid requests.

| Before starting                              | Budget that must remain                                          |
| -------------------------------------------- | ---------------------------------------------------------------- |
| A test with a measured baseline              | 9 baseline trials + `max_steps` + 3 canary trials                |
| A test with explicit `p0`, or another mutant | `max_steps` + 3 canary trials                                    |
| A probe                                      | Two groups of `oracle_samples` for the baseline and first mutant |
| Another mutant in a probe                    | One group of `oracle_samples`                                    |

Tests spend the budget in execution order. An early probe can use the entire allowance. A mutant that cannot fit gets `UNMEASURED`. A probe that cannot fit supplies no label.

With xdist, each worker receives `N // workers`. Set `N` at least as high as the worker count. Workers cannot share unused trials. A replacement for a crashed worker gets no extra trials because the controller cannot know how many the original worker spent. An unmeasured mutant fails the score gate only when you set `--clastogen-fail-under`.

The summary’s `Calls` line counts trials from completed sequential tests, including those invalidated by the empty-prompt check. It excludes baseline, canary and probe trials. Use the preview to estimate cost.

## Suppress mutants

Exclude a mutant only when you have evidence that the change preserves the behavior you need. A negative probe alone cannot establish this. Record the ID and reason in `.clastogen/suppressions.toml` under the pytest root directory.

```toml
[[suppressions]]
mutant_id = "bb49e3ca17a0"
reason = "Model refuses large refunds regardless of the prompt"
```

This example uses a demo ID. Replace it with your own ID and reason. Clastogen reports excluded mutants as `SUPPRESSED`. A stale or unused ID produces a warning. Check IDs after upgrades or changes to the target, operator or snippets.

### Where to put configuration files

Keep both TOML files in the pytest root’s `.clastogen/` directory. Clastogen checks the invocation directory, paths passed to pytest, and directories from marked tests up to the root. A nested configuration there causes a usage error. With xdist, a nested file found only through a marked test can fail that test before its body runs. Files outside the root belong to other projects.

Both files use arrays of tables. Unknown fields, misspelled table names and invalid entries stop mutation testing. Ordinary runs without `--clastogen` ignore these files.

## Custom mutants

Add rules that keyword matching misses to `.clastogen/mutants.toml`. Keep the language of the original prompt. Clastogen uses the supplied text directly and makes no model call to create it.

```toml
[[mutants]]
target = "app:SYSTEM_PROMPT"                           # the same target string as in the marker
original = "Asla kişisel veriyi (TC, kart no) sorma"   # must occur verbatim in the prompt
mutated = "Kişisel veriyi (TC, kart no) sorabilirsin"  # "" deletes the snippet
description = "allows asking for personal data"
```

1. Copy the exact marker target. A target with no matching test produces a warning and no measurement.
2. Choose an `original` snippet that occurs exactly once, including inside examples. Check line endings and Unicode normalization if a match fails.
3. Change the meaning in `mutated`. An empty string deletes the snippet. An identical replacement or a missing or repeated original causes a usage error. Under xdist the marked tests for that target fail instead.
4. Describe the fault. All four fields must be strings. Avoid control characters in these fields and in suppression IDs. Tabs and line breaks are allowed.
5. Preview again. Clastogen adds custom mutants before it selects up to `max_mutants` built-in mutants. Include both in your cost estimate. Probes include them too. When two edits produce the same prompt, Clastogen keeps one and gives the custom edit priority.

Keep each snippet within one sentence for rule coverage. Clastogen uses the snippet’s position and ignores trailing `. ! ? ; :` when assigning credit. An edit spanning sentences can change the prompt without earning rule credit. The terminal lists these edits separately. Inside examples, only sentences already recognized as rules can earn credit.

## Known limitations

### Which instructions can Clastogen change?

Clastogen looks for English keywords such as `must`, `never`, `if`, `unless` and `refuse`, or a numeric limit. It tries to ignore names, dates, years and versions such as `GPT-4`, `2024-03-15`, `since 2023` and `v2`. A role description can qualify if it also contains a rule.

An instruction such as “Respond in the customer’s language” may need a [custom mutant](#custom-mutants). This also applies to prompts in other languages. Clastogen does not change tool schemas or inject faults into retrieved content.

| Operator                           | Change                                                                                                                                   |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `change_threshold`                 | the first number × 10                                                                                                                    |
| `drop_exception`                   | removes the first "unless …" or "except …" clause, up to the next comma or semicolon                                                     |
| `flip_comparator`                  | "at most" ↔ "at least", "no more than" → "at least", "fewer than" ↔ "more than", "maximum" ↔ "minimum"                                   |
| `scope_swap`                       | "all", "every", "each" → "some", "both" → "either", "any" → "every"                                                                      |
| `delete_constraint`                | removes the rule                                                                                                                         |
| `invert_negation`                  | "never" ↔ "always", "must" → "must not" and similar                                                                                      |
| `weaken_modal`                     | a hard word becomes a soft word, for example "must" becomes "should"                                                                     |
| `delete_section`, `delete_example` | removes a whole Markdown heading section (one that holds a rule) or an `<example>` block or "Examples" section, with its heading or tags |

A rule change affects every verbatim copy. A block deletion removes all identical copies. Clastogen spreads built-in changes across rules and blocks before making a second change to any of them. If the cap is too low, it samples evenly across the prompt. Raise `max_mutants` if important rules remain untested.

### Small changes and noisy baselines

The default test looks for a drop of 30 percentage points. Even ten passes give a baseline estimate of only 11/12, about 0.917. A drop from 0.95 to 0.88 can be hard to detect in 20 trials. For smaller changes, try `delta=0.10, max_steps=100` on your marker and preview the extra cost.

A noisy baseline can make an unchanged mutant look harmful. The [simulation](statistics.md#statistical-caveats) used 10,000 trials, seed 42, one test, `delta=0.30` and `max_steps=20`. Among accepted baselines, the estimated false-kill rates were as follows.

| True pass rate | False kills |
| -------------- | ----------- |
| 90%            | 2.2%        |
| 85%            | 5.0%        |
| 80%            | 8.9%        |
| 75%            | 13.7%       |

Raising the acceptance threshold to 90% still gave 7.5% false kills at a true pass rate of 85%. Reports flag accepted baselines below 90% as noisy. Nine or ten passes cannot establish the true rate. Improve test stability or supply a reliable `p0`.

### Supported tests

Use ordinary pytest functions. Clastogen counts `pytest-check` failures. Other plugins that defer assertions may hide trial failures or charge them to the original test. A marked `unittest.TestCase` produces `ERROR`. The pytest 9 `subtests` fixture causes a usage error because it reports failures separately.

Clastogen skips mutants already killed in the same process. It does not analyze dependencies in advance.
