# How Clastogen checks a prompt

Run `pytest --clastogen --pyargs clastogen.demo` in the development environment. The [demo](README.md#demo) shows how one assertion catches two missed changes. It needs no API key.

1. [plugin.py](src/clastogen/plugin.py) validates the selected tests. Add `--collect-only` to preview extra calls.
2. [mutator.py](src/clastogen/mutation/mutator.py) finds rules and changes the prompt. [runner.py](src/clastogen/runner.py) repeats each test until it reaches a decision or a limit. [trial.py](src/clastogen/trial.py) resets fixtures using pytest internals.
3. [scoring.py](src/clastogen/reporting/scoring.py) combines results across tests. All reports use the same summary.

Run `pytest tests/test_contracts.py` before changing mutant IDs, configuration or stopping rules. Saved suppressions depend on [Mutant.create](src/clastogen/models.py). See [all checks](CONTRIBUTING.md#test-your-change).
