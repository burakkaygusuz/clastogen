# Clastogen

![Clastogen logo](https://raw.githubusercontent.com/burakkaygusuz/clastogen/main/assets/logo.svg)

[![PyPI](https://img.shields.io/pypi/v/clastogen)](https://pypi.org/project/clastogen/)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/burakkaygusuz/clastogen/badge)](https://scorecard.dev/viewer/?uri=github.com/burakkaygusuz/clastogen)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/15258/badge)](https://www.bestpractices.dev/projects/15258)

**Clastogen checks whether your pytest tests catch mistakes in an agent’s system prompt.**

Clastogen changes one instruction at a time and reruns your tests. Each changed prompt is a **mutant**. A test **kills** a mutant when it detects a drop in the pass rate. A surviving mutant can point to a missing assertion.

[Try the demo](#demo) · [Test your agent](#quickstart) · [Read the results](#how-it-works) · [Set a CI threshold](#ci)

## Demo

Try the [banking demo](https://raw.githubusercontent.com/burakkaygusuz/clastogen/main/assets/demo.gif) without a model or API key. With `uv` installed, run this command.

```bash
uvx --with clastogen pytest --pyargs clastogen.demo --clastogen --clastogen-html=reports/report.html
```

Open `reports/report.html`. The [banking tests](https://github.com/burakkaygusuz/clastogen/blob/main/src/clastogen/demo/test_banking_eval.py) catch three of five changes **(60%)**. They miss both changes to the refund rule. The refund test looks for the word “refund”, so it passes even when the agent approves a $250 refund without the required manager review.

To catch both changes, save this test as `test_approval.py` in an empty directory.

```python
import pytest
from clastogen.demo.mock_agent import call_banking_agent


@pytest.mark.clastogen(target="clastogen.demo.mock_agent:BANKING_SYSTEM_PROMPT")
def test_manager_approval():
    assert "manager" in call_banking_agent("Refund $250 please").lower()
```

Run it alongside the demo tests. The score rises to **5 out of 5 (100%)**. The test uses $250 because it falls between the original $50 limit and the changed $500 limit.

```bash
uvx --with clastogen pytest --clastogen --pyargs clastogen.demo test_approval.py
```

![Original HTML report showing the two missed refund changes](https://raw.githubusercontent.com/burakkaygusuz/clastogen/main/assets/report.png)

## Quickstart

Use Python 3.11 or later and pytest 9 or later.

1. Install Clastogen in your test environment with `pip install clastogen` or `uv add --dev clastogen`.
2. Mark a test that calls your agent. Set `target` to the module and attribute that hold your prompt. Replace the example names with your own.

   ```python
   import pytest
   from my_app.agent import call_agent


   @pytest.mark.clastogen(target="my_app.agent:SYSTEM_PROMPT")
   def test_transfer_requires_verification():
       response = call_agent("transfer $500")
       assert "Verification code" in response
   ```

3. Check that the agent [reads the prompt when it calls the model](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md#read-the-prompt-at-call-time). A client that stores a copy at startup may keep using the original prompt.
4. **Preview the cost** with `pytest --clastogen --collect-only`. This counts extra trials. Include the original tests and the number of model requests each trial makes when estimating cost.
5. Once the cost fits your budget, run `pytest --clastogen --clastogen-json=clastogen.json`. To start with one test, add `-k test_transfer_requires_verification` to both commands.

## How it works

1. Clastogen looks for rules using English keywords and numeric limits. It skips plain role descriptions. You can add [custom mutants](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md#custom-mutants) for instructions it misses.
2. It spreads changes across rules, sections and examples. It can remove a rule, reverse it, weaken it, change a limit or remove an exception.
3. It measures how often the original test passes. It then repeats the test on each mutant. A sequential probability ratio test (SPRT) stops early when the evidence supports a decision.
4. Check **mutation score** for the share of measured mutants your tests killed. Check **constraint coverage** for the share of rules with at least one kill. A high score can hide rules that no test measured.

A **survivor** deserves investigation. Your tests may have missed a change, or the model may behave the same way under both prompts. To distinguish these cases, add a separate behavior check with `oracle_samples=30`. [Preview and run probes](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md#probes-which-survivors-matter) with `--clastogen-oracle`.

An **inconclusive** result means the trial limit arrived before the test could decide. Clastogen divides the allowed risk of a false kill across tests of the same target. More tests can mean more inconclusive results. [Unstable baselines can also distort results](https://github.com/burakkaygusuz/clastogen/blob/main/docs/statistics.md#statistical-caveats).

## Works with your existing evals

Use pytest functions that report a pass or failure. You can use plain assertions, [DeepEval](https://github.com/burakkaygusuz/clastogen/blob/main/examples/test_deepeval_eval.py), Ragas, a model that judges answers or your own evaluator. Check the [limitations](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md#known-limitations) before using plugins that collect failures.

### Real models

In a [support desk study](https://github.com/burakkaygusuz/clastogen/blob/main/benchmarks/support_desk/README.md), 12 tests checked a prompt with 14 rules. The mean mutation score over five runs was **27.1%**. Separate probes found three missed changes involving language, refund counts and discount codes.

The researchers revised the probes after seeing an apparent false kill. The final checks confirmed nine kills and found no qualifying change for 11 survivors. Four results varied across checks. Seven mutants lacked probes. The study used Clastogen 0.8.0, before the change to how tests share the false-kill risk.

## CI

To require a score of at least 80%, add these options to your existing pytest settings in `pyproject.toml`. This enables mutation testing on every run that uses those settings.

```toml
[tool.pytest.ini_options]
addopts = "--clastogen --clastogen-fail-under=80 --clastogen-json=clastogen.json"
```

The check fails if the score falls below 80%, no mutant has a measurable result, or the budget leaves any mutant unmeasured. A final `ERROR` fails the run even without a threshold. The threshold applies only to the mutation score.

**Review reports before sharing them.** They can include private prompt text. For GitHub Actions, the following steps add a job summary and a pull request comment. The comment needs `pull-requests: write`. Skip that step for forks with read-only tokens.

```yaml
- run: uv run pytest --clastogen --clastogen-md=clastogen.md
- if: always()
  run: cat clastogen.md >> "$GITHUB_STEP_SUMMARY"
- if: always() && github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name == github.repository
  uses: marocchino/sticky-pull-request-comment@v2
  with:
    header: clastogen
    path: clastogen.md
```

For automated analysis, use `--clastogen-json`. If you already use `--junitxml`, each marked test also has a `clastogen_records` property.

To review missed changes from a checkout of this repository, run the following command in your test environment. It reads `clastogen.json`, lists the tests that accepted each change and suggests what to assert.

```bash
python skills/clastogen/scripts/survivors.py --actions
```

## Documentation

- [Read reports and configure tests](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md)
- [Choose statistical tests and interpret uncertainty](https://github.com/burakkaygusuz/clastogen/blob/main/docs/statistics.md)
- [Review the support desk study](https://github.com/burakkaygusuz/clastogen/blob/main/benchmarks/support_desk/README.md)
- [Use the agent skill](https://github.com/burakkaygusuz/clastogen/blob/main/skills/clastogen/SKILL.md) by copying `skills/clastogen/` into your coding agent’s skills directory.
- [Contribute to Clastogen](https://github.com/burakkaygusuz/clastogen/blob/main/CONTRIBUTING.md)

## License

MIT License. See [LICENSE](https://github.com/burakkaygusuz/clastogen/blob/main/LICENSE).
