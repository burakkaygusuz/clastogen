# Contribute to Clastogen

For a large change, open an issue first so we can agree on an approach. For a security issue, [report it privately](SECURITY.md). By participating, you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Set up a local checkout

Use Git and `uv` to clone the repository and install the development tools.

```bash
git clone https://github.com/burakkaygusuz/clastogen.git
cd clastogen
uv sync --dev
```

## Test your change

Include a test for each feature or bug fix. Run the same checks that continuous integration runs on pull requests.

```bash
uv run python scripts/check.py
```

## Follow the code style

Python code follows [PEP 8](https://peps.python.org/pep-0008/) and has type annotations. Ruff and ty enforce this with the settings in `ruff.toml` and `ty.toml`, so `scripts/check.py` shows any problem. [AGENTS.md](AGENTS.md) explains the architecture and the other rules.

## Open a pull request

Target `main`. The repository blocks direct pushes to that branch.

Use [Conventional Commits](https://www.conventionalcommits.org/) with a scope, such as `fix(stats): handle an empty sample`. The release tools use commit messages to choose version numbers and write GitHub release notes.

The maintainer reviews each contribution before merging it. By opening a pull request, you confirm that you have the right to license your work under the project's license, as the [GitHub terms](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license) state.
