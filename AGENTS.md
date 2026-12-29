# Working on Clastogen

Run `uv run python scripts/check.py` before you finish. CI runs the same script.

## How a run works

To see one without an API key, run `uv run pytest --clastogen --pyargs clastogen.demo`.

1. [plugin.py](src/clastogen/pytest_plugin/plugin.py) holds the pytest hooks. [validation.py](src/clastogen/pytest_plugin/validation.py) checks the marked tests and plans the `--collect-only` preview.
2. [mutator.py](src/clastogen/mutation/mutator.py) finds rules and changes the prompt. [runner.py](src/clastogen/execution/runner.py) repeats a test on each mutant until it reaches a decision or a limit. [trial.py](src/clastogen/execution/trial.py) resets fixtures for each repeat.
3. Each test returns one [Records](src/clastogen/core/records.py), which also crosses the xdist boundary. The payload, its decoding and the merge follow the field annotations, so a new field needs no other change.
4. [scoring.py](src/clastogen/reporting/scoring.py) merges the records into one summary, and every report reads that summary. The terminal shows what needs work. Passing details need `-v`.

## Rules

The checks enforce these rules. A failure message tells you which one you broke.

- **Fix the cause of a failure.** An inline `noqa`, `ty: ignore` or `cast` fails the checks, and so does a skipped test.
- **Keep the promises.** [promises.json](tests/contracts/promises.json) lists what users and CI rely on: names, options, mutant IDs, JSON keys and the settings of every check. Edit it only when the task asks for that change, and say so in the pull request.
- **Make a wrong state impossible to build.** Prefer a `Literal` or an enum to a string, a frozen dataclass to a dict, and a check in `__post_init__` to a comment.
- **Write each fact once.** Derive the second copy from the first. When you match on an enum or a `Literal`, end with `assert_never`, so the type checker finds every place that a new member affects.
- **Respect the layers.** `ALLOWED_PACKAGE_DEPS` in [test_architecture.py](tests/contracts/test_architecture.py) lists the allowed imports. Only [trial.py](src/clastogen/execution/trial.py) may use pytest internals. Users have only pytest installed, so do not import another package at run time.
- **Assert on values.** Coverage is 100%, but it only proves that a line ran. Check that your new test fails when you break the code.
