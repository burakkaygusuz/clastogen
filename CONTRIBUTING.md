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

## Open a pull request

Target `main`. The repository blocks direct pushes to that branch.

Use [Conventional Commits](https://www.conventionalcommits.org/) with a scope, such as `fix(stats): handle an empty sample`. The release tools use commit messages to choose version numbers and write GitHub release notes.
