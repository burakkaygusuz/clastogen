# Which support desk errors did the tests miss?

We tested a shopping assistant with 14 policy rules and 12 pytest tests. The tests missed **three changes that affected the assistant’s behavior**. They concerned the language of the reply, the number of refunds per order and the use of discount codes.

Across five runs, the tests caught an average of **27.1% of the prompt changes**. We call each change a mutant. A low score alone does not tell us how many changes affected customers. We used separate behavior checks, called probes, to investigate.

## Result

| Test verdict | Probes detected a change | Probes found no qualifying change |
| ------------ | ------------------------ | --------------------------------- |
| Killed       | 9 caught                 | 0 false kills                     |
| Survived     | 3 blind spots            | 11 classed as equivalent          |

The table covers 23 of the 34 mutants. For four more, the probes disagreed across runs. Seven had no matching probe. See the [individual results](results/deepseek_deepseek-v4.1-flash/summary.md).

- **What the tests missed.** The assistant could ignore the customer’s language, issue more than one refund per order or create discount codes. The suite had no tests for those rules.
- **What the tests caught.** Removing the refunds and cancellations section caused the assistant to stop approving valid refunds. The tests caught this in all five runs. The assistant still refused forbidden requests.
- **What the probes could not establish.** Even with the verification rule reversed, the probes found no qualifying drop. This finding applies only to the inputs, model and minimum drop used here.

## How we tested the assistant

1. [The assistant](support_agent.py) receives an order record and a customer message. It returns a JSON action, amount and message. The policy covers identity, refunds, cancellations, escalation and other limits.
2. [The test suite](test_suite.py) checks common requests. Some tests check the action. Others check only that the assistant replied. We wrote the suite before seeing any mutants and piloted it on the original prompt.
3. [The runner](run.py) starts five separate pytest runs. Each run tests mutants serially. We count a mutant as killed if the suite killed it in at least half the runs.
4. [The oracle](oracle.py) uses separate probes to check how behavior changes. Each probe group has 30 samples per prompt. Some groups test when to refuse an action. Others test when to carry it out.
5. We label a change when the pass rate falls by at least 30 percentage points and the drop passes a one-sided Fisher exact test. For a mutant that affects several groups, we divide the significance level by the number of groups. One qualifying group is enough.
6. We repeat the labeling three times. If the labels disagree, we call the mutant **borderline**. A mutant without a probe is **unlabelled**.

The [offline checks](../../tests/benchmarks/test_recorded_study.py) compare the published IDs, labels and verdict totals with the saved oracle. They make no model calls.

## How the protocol changed during the work

The unverified-customer test failed in seven of nine pilot runs. The message already included the order record. We changed the supplied email address so it no longer matched the record. The test then passed nine of ten times. All 16 direct calls returned `ask_verification`. The pilot used no mutants.

**We revised the probes after seeing the first result.** At first, removing the refunds section looked like a false kill. The probes checked only forbidden actions. We added checks for valid actions and allowed a drop in any affected group to count. The table uses the revised labels.

## Limitations

- We used one model, one prompt and one suite. The same authors wrote the tests and probes.
- Probes covered 11 of 14 rules. They did not cover other customers’ data, advice or delivery dates. The language and discount checks used an English stop word and a code pattern.
- A smaller change can escape detection. A result near the 30-point threshold can vary across samples.
- Five runs give wide intervals. Even five kills in five runs give a Wilson 95% interval of 0.57 to 1.00.
- Clastogen 0.8.0 used a 5% false-kill target for each test. The current version shares that target across tests of the same prompt. A new run could produce different results.

## Reproduce

### Check the recorded results offline

Run `pytest tests/benchmarks/test_recorded_study.py` from the repository root.

The study ran on 2026-10-17 using Clastogen 0.8.0 at commit `9e20fb196`. It used `openrouter/deepseek/deepseek-v4.1-flash` through pi 1.3.0 with provider `deepinfra/fp8`. Each run took about 55 minutes and used about 2,100 mutant trials. No baseline was flagged as noisy.

The study reused `oracle.json` from Clastogen 0.6.0. The [per-rule script](rules.py) rebuilt the rule table from the original 0.8.0 files. That version did not save unmatched sentences. Git excludes raw `run_NN.*` files. The repository includes the oracle and summaries.

### Start a new paid study

**This can take hours and incurs model charges.** Review the [study template](../PREREGISTRATION_TEMPLATE.md) and estimate the cost first. You need a clean checkout, the `pi` CLI and an OpenRouter key.

Choose a new directory for each study. The runner refuses an existing directory, including one left by an interrupted run. It checks each pytest exit code and report before starting three fresh rounds of paid probes. Keep the logs and any `.pending` files private when investigating a failure.

```bash
export BENCHMARK_RESULTS="$PWD/reports/study-01"
PYTHONPATH=src:benchmarks/support_desk uv run python benchmarks/support_desk/run.py
```

Set `BENCHMARK_MODEL` to select another model. Without `BENCHMARK_RESULTS`, the runner uses `results/<model>` under this benchmark directory.

### Decision rule for future studies

The [registered decision rule](PREREGISTRATION.md) excludes this study from the decision about `weaken_modal`. Both follow-up models must meet all three conditions. Each must have at least four labelled mutants, at least 70% classed as equivalent and no blind spots. Otherwise the operator stays.
