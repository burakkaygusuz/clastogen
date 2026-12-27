# Working on Clastogen

Run `uv run python scripts/check.py` before you finish. CI runs the same script. [CONTEXT.md](CONTEXT.md) explains how a run works.

- **Fix the cause of a failure.** Do not add a `noqa`, `ty: ignore`, `cast` or per-file ignore, and do not loosen a limit or a rule to get a pass.
- **Do not edit an expected value in [test_contracts.py](tests/contracts/test_contracts.py).** Users have saved those mutant IDs and call those names. Change one only when the task asks for a breaking change, and say so.
- **Write each fact once.** Derive the second copy from the first. When you match on an enum or a `Literal`, end with `assert_never`, so the type checker finds every place that a new member affects.
- **Respect the layers.** `ALLOWED_PACKAGE_DEPS` in [test_architecture.py](tests/contracts/test_architecture.py) lists the allowed imports. Only [trial.py](src/clastogen/execution/trial.py) may use pytest internals.
