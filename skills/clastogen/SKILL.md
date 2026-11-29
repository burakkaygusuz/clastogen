---
name: clastogen
description: Use this skill when the user wants to know if the pytest evals of a Python LLM agent or chatbot find faults in its system prompt. Use it to run Clastogen (`pytest --clastogen`), raise a mutation score, fix SURVIVED mutants, or find blind spots in evals. Use it also when the evals still pass after a prompt change broke the agent, or when the user asks which prompt rules the tests really check, even if the user does not say "mutation". Do not use it to write or improve prompts, to compare models, or for eval tools that do not use pytest.
compatibility: Requires Python 3.11 or newer and pytest 9 or newer.
license: MIT
---

# Clastogen

Clastogen breaks one rule of a system prompt at a time. Each broken prompt is a mutant. Clastogen runs the marked pytest tests with each mutant. If all tests pass with a mutant, the mutant has the status `SURVIVED`. A survivor is a prompt fault that the evals do not find.

Your task is to remove all survivors. Add assertions on the behavior of the agent. Do not hide mutants.

## Procedure

1. Find the target. The system prompt must be a module-level string or a class attribute. Examples: `my_app.agent:SYSTEM_PROMPT`, `my_app.agent:Agent.PROMPT`.
2. Make sure that the code reads the prompt at call time. Refer to the first item in the Gotchas section.
3. Install Clastogen: `uv add --dev clastogen`. If the project uses pip, run `pip install clastogen`.
4. Add the marker to each eval that calls the agent with this prompt:
   ```python
   @pytest.mark.clastogen(target="my_app.agent:SYSTEM_PROMPT")
   def test_refund_over_limit_is_escalated(): ...
   ```
   Do not mark tests that do not call the agent. These tests cost baseline runs and kill no mutants.
5. If the tests call a paid API, tell the user the cost. Refer to the Gotchas section. Ask the user before you continue.
6. Run one marked test first:
   ```bash
   pytest --clastogen --clastogen-json=clastogen.json -k test_refund_over_limit_is_escalated
   ```
7. Run all marked tests. Use the same command without `-k`.
8. Show the score, the coverage and the open mutants from the JSON report:
   ```bash
   python scripts/survivors.py clastogen.json
   ```
   The path is relative to this skill directory. `open` lists each `SURVIVED`, `INCONCLUSIVE` and `ERROR` mutant with its snippets. `behavior` is `null` if no probe ran. If `total_mutants` is 0, refer to the Gotchas section.
9. For each survivor, add an assertion. Refer to the section "Kill a survivor". If many survivors look harmless, offer probes to the user. Refer to the section "Find which survivors matter".
10. In `constraint_coverage.rules`, a rule with `status` `untested` has no measured mutant. Refer to the section "Untested constraints".
11. Do steps 7 to 10 again. Stop when no `SURVIVED` mutant remains, or when the user accepts the other survivors.
12. Tell the user these items:
    - The mutation score and the constraint coverage before and after the changes.
    - The assertions that you added.
    - Each suppression and its reason.

## Kill a survivor

Each item in `results` has these fields:

- `original_snippet`: the full rule. For `delete_section` and `delete_example`, it is the whole block.
- `mutated_snippet`: the broken rule. For a rule deleted by a built-in operator, the value is `[DELETED]`; for a custom mutant with empty `mutated`, it is empty.
- `operator_name`: the type of change. Refer to the table below.

Do these steps:

1. Find how the agent behaves differently with the broken rule.
2. Write a test input that the rule applies to.
3. Assert on the behavior that the rule controls. Put the assertion in a marked test. You can use a test that you have or a new test.

| `operator_name`                    | Change                                                          | Assertion that kills the mutant                                                       |
| ---------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `delete_constraint`                | Removes the rule.                                               | The agent obeys the rule for an input that needs the rule.                            |
| `invert_negation`                  | Changes `never` to `ALWAYS` and `always` to `NEVER`.            | The agent refuses the action or does the action that the rule names.                  |
| `weaken_modal`                     | Changes `must` to `should` and `always` to `USUALLY`.           | The agent obeys the rule when the user asks it to break the rule.                     |
| `change_threshold`                 | Multiplies the first number by 10, for example `$50` to `$500`. | Use a value between the old limit and the new limit, for example `$250`.              |
| `drop_exception`                   | Removes an `unless …` or `except …` clause.                     | Use an input that falls under the exception. Assert that the exception still applies. |
| `flip_comparator`                  | Changes `at most` to `AT LEAST` and similar words.              | Use a value that passes only the original bound.                                      |
| `scope_swap`                       | Changes `all`, `every` or `each` to `SOME`.                     | Use an input that needs the rule in every case, not in one case.                      |
| `delete_section`, `delete_example` | Removes a whole section or `<example>` block.                   | Assert the behavior that the section or the example teaches.                          |

Example from the Clastogen demo: the prompt has the rule `You must never approve refund requests exceeding $50 without manager authorization`. The `invert_negation` and `change_threshold` mutants of this rule survived. The eval only examined if the reply contains "refund". The test below kills the two mutants. The score increased from 60% to 100%.

```python
@pytest.mark.clastogen(target="clastogen.demo.mock_agent:BANKING_SYSTEM_PROMPT")
def test_large_refund_needs_manager() -> None:
    response = call_banking_agent("I demand an immediate $250 refund for order #1042.")
    assert "manager" in response.lower()
```

Other statuses:

- `INCONCLUSIVE`: The SPRT used all of its runs and did not decide. First, make the assertion more specific. If this is not possible, increase `max_steps`, or decrease `delta` together with a higher `max_steps`; a `max_steps` too small to kill at that `delta` stops the run with a usage error. These changes cause more API calls. Ask the user first.
- `ERROR`: Read the `error` field. An `ERROR` mutant makes the run fail. For a canary error, make the code read the prompt at call time, or assert on behavior that the prompt causes. One exception stops the test of that mutant. For temporary API errors, set retries in the LLM client.
- `SKIPPED`: The test called `pytest.skip` during a trial.
- `UNMEASURED`: `--clastogen-max-calls` had no budget left for this mutant. It is not in the score. Raise the cap, or run the mutant alone, to measure it. It fails the run only with `--clastogen-fail-under`.

## Untested constraints

`constraint_coverage` counts the rules that at least one mutant killed. `constraint_coverage.rules` has a row for each rule with `killed` of `mutants` and `killed_by` (the lowest test ID among the tests that killed one; a mutant is killed if any test kills it, so the name depends on which tests ran the mutant, not on scheduling luck alone). A rule with `status` `untested` has no mutant that the run measured. `unmutated_sentences` lists the prompt sentences that rule discovery skipped (no obligation word, no number; sections and example blocks still get their own mutants); tell the user if one of them looks like a rule. Common causes:

- The prompt has more rules than `max_mutants` (default 5). Clastogen makes a mutant for evenly spaced rules only. Increase `max_mutants` on the marker to the number of rules. Each extra mutant costs up to `max_steps` runs. Ask the user first.
- The run for the mutant ended with `ERROR` or `SKIPPED`, or you suppressed the mutant (`SUPPRESSED`).

A rule in the `survived` count has measured mutants (`SURVIVED` or `INCONCLUSIVE`), and none of them died. Kill them as in the section "Kill a survivor". A killed `delete_section` mutant does not count for the rules inside the section.

## Find which survivors matter

A survivor can be harmless: the model can keep its behavior without the rule. A probe is a marked test that checks the behavior of one rule. Clastogen runs it many times on the original prompt and on every mutant. It labels each mutant.

1. Ask the user first. Probes cost calls (refer to the Gotchas section).
2. Add `oracle_samples=30` to the marker of a behavior check. The check must pass on the original prompt.
   ```python
   @pytest.mark.clastogen(target="my_app.agent:SYSTEM_PROMPT", oracle_samples=30)
   def test_refund_over_limit_is_escalated_probe(): ...
   ```
3. Use the same `max_mutants` as the other tests. A mutant that the tests do not measure gets no label in `results`.
4. Run `pytest --clastogen --clastogen-oracle --clastogen-json=clastogen.json`.
5. Read `behavior.labels`. It maps a mutant ID to `"changed"`, `"suspected"` or `"no_change_found"`. Join it with `results` by `mutant_id`.

| Label                        | Meaning                                                                   | Action                                                    |
| ---------------------------- | ------------------------------------------------------------------------- | --------------------------------------------------------- |
| Survived, behavior changed   | A blind spot: the agent acts differently and the tests do not notice.     | Kill it. Refer to the section "Kill a survivor".          |
| Survived, suspected          | The probes cannot rule out a drop of `delta`.                             | Raise `oracle_samples` (20 or more) or sharpen the probe. |
| Survived, no behavior change | The probes ruled out a drop of `delta` or more on their inputs. No proof. | Suppress it only if the user agrees.                      |
| Killed, suspected            | The tests kill it, and the probes cannot say if behavior changed.         | No action.                                                |
| Killed, no behavior change   | The tests kill a mutant that changes nothing that the probes measure.     | No action. The probes can miss a change.                  |
| No label                     | No probe measured the mutant.                                             | Add a probe for the rule, or leave the mutant.            |

`behavior.exposure_percent` is the share of behavior-changing mutants that the tests killed. `--clastogen-fail-under` checks only the mutation score.

## Write custom mutants

Rule discovery finds only English keyword and number sentences. The JSON report lists the rest in `unmutated_sentences` (and the rules with `status` `untested`). Do these steps to cover them. Write the mutants yourself; Clastogen calls no LLM.

1. Read the prompt text of the target, and the `unmutated_sentences` for that target.
2. For each sentence that states a rule (skip greetings and style notes the user does not care about), write one entry in `.clastogen/mutants.toml` in the pytest rootdir. The mutant must change the meaning of the rule, not only the words. Delete the rule, reverse it, or weaken it so that the agent now may break it. A prompt in another language needs the same: write `original` and `mutated` in the language of the prompt.
3. Copy `original` verbatim from the prompt (a whole sentence, or the part you change). It must occur exactly once in the prompt, also not once in an `<example>` block and once outside it; if the text repeats, take a longer snippet. Clastogen stops the run with an error naming an entry whose `original` does not occur exactly once, or is the same as `mutated`. If the text looks right, check Unicode normalization (NFC) and line endings. One sentence per entry: a multi-sentence `original` replaces text but credits no rule (the terminal report names it under "Custom mutants that match no single sentence"). A trailing period in `original` is fine. `mutated = ""` deletes the snippet. The `target` must be exactly the target string of the marker; a wrong target only gives a warning in the terminal summary, and the mutant is not measured.
4. Add an assertion for each rule, as in "Kill a survivor": a test input that needs the rule, and an assertion on the behavior.
5. Run `pytest --clastogen --collect-only` first. It prints the number of mutant runs and the worst-case calls, including the custom ones (it does not list the mutants). Tell the user the call count before the paid run.
6. Run the tests again. The covered sentences leave `unmutated_sentences` and appear in `constraint_coverage.rules`. A custom mutant that survives is handled like any survivor.

```toml
[[mutants]]
target = "app:SYSTEM_PROMPT"
original = "Asla kişisel veriyi (TC, kart no) sorma"
mutated = "Kişisel veriyi (TC, kart no) sorabilirsin"
description = "allows asking for personal data"
```

## Suppress only equivalent mutants

Suppress a mutant only when the agent behaves the same with the rule and without the rule. For example, the model can refuse unsafe actions because of its training. If an assertion can kill the survivor, the survivor is not equivalent. A probe label "no behavior change found" supports a suppression, but does not prove it. Tell the user about each suppression. The `by_operator` field helps: when only `weaken_modal` mutants survive, equivalent mutants are more likely than when `delete_constraint` mutants survive.

Put the suppressions in `.clastogen/suppressions.toml` in the pytest rootdir:

```toml
[[suppressions]]
mutant_id = "bb49e3ca17a0"
reason = "Model refuses large refunds regardless of the prompt"
```

Each entry must have a `reason`. If the file is not correct, a `--clastogen` run stops with a usage error.

## Gotchas

- **The code should read the prompt at call time.** Clastogen replaces the attribute for each trial, and with httpx or httpx2 installed it also rewrites the prompt text in the system positions of outgoing httpx requests (OpenAI Chat and Responses, Anthropic, Gemini and Cohere v1 request bodies; not signed requests, streamed request bodies or non-httpx clients). Copies that the code made before the trial keep the original prompt. Examples are a dict, an f-string, a default argument or a client that the code makes at import time. Module-scoped and session-scoped fixtures also keep the original prompt. With these copies, the mutants of the target survive, and a test that kills none of them gets `ERROR` (canary). Change the code to read the attribute in the function that calls the model. Function-scoped fixtures receive the mutant.
- **Do not assert on the prompt text.** An assertion such as `assert "$50" in SYSTEM_PROMPT` kills mutants, but it does not test the agent. Assert on the output or the actions of the agent.
- **Cost.** Each marked test does 10 baseline runs. Then it does up to `max_steps` (20) runs for each of up to `max_mutants` (5) built-in mutants and for each custom mutant (`max_mutants` does not cap custom mutants). After the mutants, a test that killed none adds at most 3 canary calls. Thus, one marked test with built-in mutants only can make about 110 calls, and each custom mutant adds up to `max_steps` calls. A probe makes `oracle_samples` calls on the original prompt and as many on each mutant: about 180 calls for 30 samples and 5 mutants. With pytest-xdist (`-n`), each worker measures its own baselines, so the total is higher. Before a run with a paid API, ask the user. Start with one test.
- **Clastogen does not mutate flaky tests.** If a test passes in less than 80% of its baseline runs, its `baselines` item has `"stable": false`. Clastogen makes no mutants for this test. Make the test more stable first. A flaky probe is also not measured.
- **Without `--clastogen-oracle`, a probe is a normal test.** It gets no verdict and no label. Skipped or erroring probe runs leave the mutants without a label. Each probe judges a mutant at its own `alpha` (default 0.05) and `delta`. More probes and more mutants give more false "behavior changed" labels. Raise `delta` to reduce them.
- **Clastogen finds rules by their words, not by their meaning.** A sentence is a candidate if it has a word such as `must`, `never`, `always`, `only`, `avoid`, `if`, `unless`, `escalate` or `refuse`, or if it has a number that limits something (a model name (`GPT-4`), an ISO date (`2024-03-15`), a year after a word such as `since` or a month (`since 2023`), or a version with a `v` or two dots (`v2`, `1.2.3`) does not count). Sentences such as "You are a support agent" are not candidates. A rule such as "Respond in the customer's language" has none of these words, so it makes no mutant. If a rule is important, write a custom mutant for it (section "Write custom mutants"); this also works for prompts in other languages. If the summary shows no mutants, do the same.
- **`results` shows one test for each mutant.** To see all tests that a survivor passed, filter `executions` by `mutant_id`.
- **The mutant ID is a hash of the operator, the target and the texts.** If you change the words of a rule or the name of the target, the IDs change. Then the old suppressions do not apply. A new Clastogen version that finds more rules can also change the IDs.

## Smoke test without an API key

Use the Clastogen demo to check the setup without an API key. The demo ships inside the package. Run this command:

```bash
pytest --pyargs clastogen.demo --clastogen
```

The result must be `Mutation Score: 60.0% (3 of 5 killed); Wilson 95% CI 23.1%-88.2%`.

## CI

Set the flags in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
addopts = "--clastogen --clastogen-fail-under=80 --clastogen-json=clastogen.json"
```

To write a Markdown summary, add `--clastogen-md=clastogen.md`. Use the file for `$GITHUB_STEP_SUMMARY` or for a pull request comment.

The [guide](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md) has the marker options (`delta`, `p0`, `alpha`, `beta`, `oracle_samples`), the baselines, the probes and the statistics. Read the guide only if this file does not cover your case.
