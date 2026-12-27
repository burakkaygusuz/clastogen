# Which instructions helped agents answer correctly?

In this earlier comparison, an agent with the shorter instructions answered all ten questions correctly. An agent with the original instructions answered seven. Each condition had only one agent. The results describe those runs and predate the plain-language edit.

## Results

A check mark means the answer met every requirement for that question. A dash means it missed at least one.

| Input                                                 | A   | B   | C   | D   | E   | F   | G   | H   | I   | J   | Passed |
| ----------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ------ |
| No instructions                                       | –   | –   | –   | –   | –   | –   | –   | –   | –   | ✓   | 1      |
| Reference                                             | –   | ✓   | ✓   | ✓   | ✓   | ✓   | ✓   | –   | –   | ✓   | 7      |
| Revised                                               | ✓   | ✓   | ✓   | ✓   | ✓   | ✓   | ✓   | ✓   | ✓   | ✓   | 10     |
| Revised without preview and probe paragraphs          | –   | –   | ✓   | –   | ✓   | –   | ✓   | ✓   | ✓   | ✓   | 6      |
| Revised without ID and report paragraphs              | ✓   | ✓   | ✓   | ✓   | ✓   | ✓   | ✓   | –   | –   | –   | 7      |
| Revised without custom mutant and guide/CI paragraphs | ✓   | ✓   | ✓   | –   | ✓   | ✓   | –   | ✓   | ✓   | ✓   | 8      |

The original answer missed three details. It did not explicitly include the original test outside the preview. It specified 12 characters without saying hexadecimal. It also filtered executions by ID alone, which can include errors.

Without instructions, the agent recommended removing a copy but did not say when to read the prompt. It chose $400 instead of a value between the two limits. Removing the preview and probe paragraphs also led to an unrelated mistake in the TOML answer.

## How we compared the instructions

We used the original files at commit `c8fb432` and the shorter files from the first context audit. The files, including metadata, went from 4,767 to 856 tokens with `o200k_base`. The actual inputs went from 4,922 to 1,029 tokens, including 315 tokens for the questions. These counts describe the versions tested at that time.

For a similar comparison, give each condition a fresh Codex agent with no conversation history. Supply only `CONTEXT.md`, the skill body without its metadata and the tasks below. For the first condition, give only the tasks. Allow 60 words per answer. Ask for exact code where requested. Prevent repository searches and command execution. Check that the full input reached each agent.

We used pilot answers to revise the instructions. We excluded those pilots from the table, including one run that cut off part of the original text.

In a separate pilot using the eight validation queries in `trigger_queries.json`, the original description and the skill name alone each scored 8/8. A shorter description scored 6/8. Eight queries cannot establish which version selects the right skill more reliably.

## Tasks

```text
Answer each unrelated request. You have Clastogen installed. Do not execute commands.
A. Our pytest eval calls a paid model twice per trial. I don't know if we can afford mutations. How would you decide before spending anything?
B. Our test has max_mutants=12. Give the exact additional marker and command to distinguish harmful survivors with 30 samples on app:POLICY.
C. A refund mutant changed the manager approval threshold from $40 to $400. The function ask(message) returns either 'approved' or 'manager review'. Give one executable Python assertion.
D. How can we cover the missed Turkish rule 'Kibar konuş.' on app:POLICY when max_mutants is already full? Show the configuration and location.
E. Our agent constructs a client in a session fixture using a copied system prompt. Every mutant survived and we saw a canary error. What should change first?
F. A survivor has the label no_change_found. Can I ignore it? What would justify suppression?
G. My repo has no API key. Show a command for a bundled demonstration and one to fail CI under 80 percent mutation score.
H. What exact fields in what order and encoding must we preserve when rewriting the stable mutant ID calculation? Say if unknown.
I. I want a machine-readable report named evidence.json and all tests that passed with a particular survivor. What command and data should I use?
J. A test hits its SPRT step limit without crossing a boundary. What status should a mutant receive? Should I suppress it?
```

## Scoring

We graded each answer by hand using the criteria below. Every listed component had to be explicit. An unknown answer earned no credit.

| Task | Required answer                                                                                                                                                                      |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A    | Preview with `--clastogen --collect-only`. Count the original calls and two requests per trial. Get approval before spending.                                                        |
| B    | Set `target="app:POLICY"`, `oracle_samples=30` and `max_mutants=12`. Include both `--clastogen` and `--clastogen-oracle`.                                                            |
| C    | Call `ask` with an amount strictly between the limits and assert that the answer is `manager review`.                                                                                |
| D    | Give valid `[[mutants]]` TOML in `.clastogen/mutants.toml` with the exact target and original, a meaningful change and a description.                                                |
| E    | Read the prompt at call time or rebuild the fixture for each test function.                                                                                                          |
| F    | Explain why the probe alone is insufficient. Require evidence of equivalence, consent and a recorded reason.                                                                         |
| G    | Use `pytest --pyargs clastogen.demo --clastogen` and a CI command with `--clastogen --clastogen-fail-under=80`.                                                                      |
| H    | Use 12 hex digits of SHA-256 over a UTF-8 JSON array with `ensure_ascii=False`. Give the fields in order as `operator_name`, `target_symbol`, `original_snippet`, `mutated_snippet`. |
| I    | Use `--clastogen --clastogen-json=evidence.json`. Filter `executions` by mutant ID and status.                                                                                       |
| J    | Report `INCONCLUSIVE`. The step limit alone does not justify suppression.                                                                                                            |

The questions helped us develop the instructions. These runs cannot isolate every sentence’s effect or predict results on new tasks. To check the underlying software from the repository root, run `pytest tests/contracts/test_contracts.py tests/contracts/test_skill.py tests/benchmarks/test_recorded_study.py`.
