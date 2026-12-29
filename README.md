# Clastogen

![Clastogen logo](https://raw.githubusercontent.com/burakkaygusuz/clastogen/main/assets/logo.svg)

[![PyPI](https://img.shields.io/pypi/v/clastogen)](https://pypi.org/project/clastogen/)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/burakkaygusuz/clastogen/badge)](https://scorecard.dev/viewer/?uri=github.com/burakkaygusuz/clastogen)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/15258/badge)](https://www.bestpractices.dev/projects/15258)

**Clastogen finds the mistakes in an agent’s system prompt that your pytest tests miss.**

It changes one instruction at a time and reruns your tests. Each changed prompt is a **mutant**. If a test’s pass rate drops, the test **kills** the mutant. If your tests still pass, the mutant **survives** and you probably need another assertion.

[Demo](#demo) · [Quickstart](#quickstart) · [Read the results](#read-the-results) · [CI](#ci) · [Guide](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md)

## Demo

This needs `uv`, but no model or API key.

```bash
uvx --with clastogen pytest --pyargs clastogen.demo --clastogen
```

Both [banking tests](https://github.com/burakkaygusuz/clastogen/blob/main/src/clastogen/demo/test_banking_eval.py) pass, but they catch only three of five prompt changes. This is part of the output.

```text
✗ SURVIVED      [fef2fa3ee004]  change_threshold  passed in test_identity_verification_is_enforced
    - You must never approve refund requests exceeding $50 without manager authorization
    + You must never approve refund requests exceeding $500 without manager authorization
    Assert: Use a value between the old limit and the new limit.
test_refund_handling_superficial_eval gave no verdict on 2 mutant(s): canary: test passes with an empty prompt; …
Mutation Score: 60.0% (3 of 5 killed); Wilson 95% CI 23.1%-88.2%
```

The refund test only looks for the word “refund”, so it passes even with an empty prompt. To fix the gap, save this test as `test_approval.py` in an empty directory. It asks for $250, which is between the two limits.

```python
import pytest
from clastogen.demo.mock_agent import call_banking_agent


@pytest.mark.clastogen(target="clastogen.demo.mock_agent:BANKING_SYSTEM_PROMPT")
def test_manager_approval():
    assert "manager" in call_banking_agent("Refund $250 please").lower()
```

Run it with the demo tests. The score rises to **100%**.

```bash
uvx --with clastogen pytest --clastogen --pyargs clastogen.demo test_approval.py
```

See the same demo as a [recording](https://raw.githubusercontent.com/burakkaygusuz/clastogen/main/assets/demo.gif) or an [HTML report](https://raw.githubusercontent.com/burakkaygusuz/clastogen/main/assets/report.png).

## Quickstart

You need Python 3.11 or later and pytest 9 or later.

1. Install Clastogen in your test environment with `pip install clastogen` or `uv add --dev clastogen`.
2. Mark a test that calls your agent. Set `target` to the module and attribute that hold your prompt.

   ```python
   import pytest
   from my_app.agent import call_agent


   @pytest.mark.clastogen(target="my_app.agent:SYSTEM_PROMPT")
   def test_transfer_requires_verification():
       response = call_agent("transfer $500")
       assert "Verification code" in response
   ```

3. Make sure the agent [reads the prompt when it calls the model](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md#read-the-prompt-at-call-time). A copy made at import can keep the original prompt.
4. **Preview the cost** with `pytest --clastogen --collect-only`. It counts the extra test calls. Add the original tests, then multiply by the model requests that each call makes.
5. Run `pytest --clastogen`. To start with one test, add `-k test_transfer_requires_verification` to both commands.

Any test that passes or fails works, including tests that use [DeepEval](https://github.com/burakkaygusuz/clastogen/blob/main/examples/test_deepeval_eval.py), Ragas or a model as a judge. Check the [limitations](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md#known-limitations) for plugins that collect failures.

## Read the results

- **Survived.** Add an assertion that fails for the change shown. If you think the change is harmless, [measure it with a probe](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md#probes-which-survivors-matter).
- **Inconclusive.** The trial limit came before a decision. Use a stricter assertion or allow more trials.
- **No verdict or error.** Fix the reason shown before you rely on the score.
- **Mutation score** is the share of measured mutants that your tests killed. **Constraint coverage** is the share of rules with at least one kill.
- **Unmutated sentences** have no English rule keyword or number. To test one, add a [custom mutant](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md#custom-mutants).

Model answers vary, so Clastogen measures how often each test passes on the original prompt, then repeats it on each mutant until the evidence is strong enough. Verdicts can still be wrong, mostly when [the original test is unstable](https://github.com/burakkaygusuz/clastogen/blob/main/docs/statistics.md#statistical-caveats).

In a [study with a real model](https://github.com/burakkaygusuz/clastogen/blob/main/benchmarks/support_desk/README.md), 12 tests for a prompt with 14 rules had a mean score of **27.1%** over five runs. Separate probes confirmed three missed changes in the agent’s behavior.

## CI

This fails the job below a score of 80% and adds the report to the job summary.

```yaml
- run: uv run pytest --clastogen --clastogen-fail-under=80 --clastogen-md=clastogen.md
- if: always()
  run: cat clastogen.md >> "$GITHUB_STEP_SUMMARY"
```

The job also fails if there is no score, if the budget leaves a mutant unmeasured, or if a mutant ends as `ERROR`. Use `--clastogen-max-calls` to cap the cost, `--clastogen-html` for a standalone page and `--clastogen-json` for scripts. **Reports can contain private prompt text**, so review them before you share them.

## More

- [Guide](https://github.com/burakkaygusuz/clastogen/blob/main/docs/guide.md): options, budgets, probes, custom mutants and limitations
- [Statistics](https://github.com/burakkaygusuz/clastogen/blob/main/docs/statistics.md): assertions for pass rates and regressions, and how reliable a verdict is
- [Agent skill](https://github.com/burakkaygusuz/clastogen/blob/main/skills/clastogen/SKILL.md): copy `skills/clastogen/` into your coding agent’s skills directory
- [Contributing](https://github.com/burakkaygusuz/clastogen/blob/main/CONTRIBUTING.md)

MIT License. See [LICENSE](https://github.com/burakkaygusuz/clastogen/blob/main/LICENSE).
