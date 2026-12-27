# Try Clastogen without an API key

Run the banking demo with `uv`. The [mock agent](../src/clastogen/demo/mock_agent.py) runs locally and makes no paid calls.

```bash
uvx --with clastogen pytest --pyargs clastogen.demo --clastogen
```

## Why do both tests pass with a score of 60%?

Both [tests](../src/clastogen/demo/test_banking_eval.py) pass on the original prompt. Clastogen then makes five changes.

- The identity test checks that the agent asks for verification. It catches all three changes to that rule.
- The refund test checks the length of the reply and looks for “refund”. It misses both changes to the approval rule. Even an unauthorized approval contains the word “refund”.

## Check the fix

Ask for a $250 refund. Check that the agent requires a manager’s approval. The [walkthrough](../tests/test_skill.py) adds this assertion in an isolated test project. It checks that the score rises from 60% to 100%.

From a development checkout, run `pytest tests/test_skill.py`.

## Try the statistical assertions

Run `pytest examples/test_stats_usage.py` for [repeatable examples](test_stats_usage.py) of pass-rate and regression checks. See [Statistics](../docs/statistics.md) for the assumptions behind them.
