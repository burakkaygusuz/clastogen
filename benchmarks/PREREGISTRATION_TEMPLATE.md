# Plan a benchmark study

Copy this template to `benchmarks/<study>/PREREGISTRATION.md`. Replace the italic prompts with your answers. **Commit the plan before the first paid model call.** Publish a result only if the plan’s commit predates the first run file.

## Question

_Write one question you can answer with yes or no. Use a separate plan for each claim._

## Claim this supports

_Quote the claim from the README, pull request or release notes. A feature without a claim needs no study._

## Material

- **Prompts.** _Give the public URL and commit or name the owner. Include the license. If you cannot redistribute a prompt, provide its hash and keep the text out of the repository._
- **Tests.** _Who wrote them? What did they use? Had they seen any mutants? If the test author also wrote the mutants or probes, mark the tests “not independent” in the results._
- **Oracle.** _Describe the probes that distinguish missed behavior changes from equivalent mutants. Name the authors and sample counts. Mark results without oracle labels “unvalidated”._
- **Mutants.** _List built-in operators, custom mutants, their authors and the value of `max_mutants`._

## Setup

- **Model and provider.** _Record the exact model and provider pin._
- **Code.** _Record the Clastogen commit and confirm that the working tree is clean._
- **Settings.** _List changes to defaults such as `max_steps`, `delta`, `alpha` and `p0`. Write “none” if you use all defaults._
- **Runs.** _How many serial runs and independent rounds of oracle labeling will you use?_

## Budget

- **Estimate.** _Run `pytest --clastogen --collect-only`. Include original tests, requests per trial, repeats and probes. Record the estimated cost and the source of the price per call._
- **Limit.** _Set a dollar amount. Stop there and report the data collected so far._

## Measures

_Define the mutation score, the table comparing verdicts with oracle labels, and the share of runs that kill each mutant. Give each denominator. Define borderline and unlabelled cases and exclude them from the relevant denominator._

## Decision rule

_Write a rule someone else can apply to the published summaries. State which outcome supports the claim and which refutes it. Do not add criteria after the first run._

## Validity checks

- Identify any tests with rejected or noisy baselines in each run.
- Check that the oracle and each run contain exactly the same mutant IDs.
- _List any other checks whose failure would invalidate the result._

## Publication

- _Say where readers can find the raw `run_NN.*` files and oracle labels. Commit them or provide release assets with hashes._
- Record changes after the first run in a dated **Deviations** section of the results. Explain each change. Keep the original plan unchanged.
- List failed and invalid runs and explain why each failed.
- _State what the study cannot establish. Consider the models, providers, prompts and authors involved._
