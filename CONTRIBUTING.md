# Contributing to PyCIE

Thank you for your interest in contributing to PyCIE! This document provides guidelines for contributing to the project.

## Code of Conduct

Please note that this project adheres to a [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

## How to Contribute

### Reporting Bugs

- Check if the bug has already been reported in [Issues](https://github.com/song/pycie/issues).
- If not, open a new issue using the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.md).
- Include a minimal reproducible example, expected behavior, and actual behavior.

### Suggesting Enhancements

- Open an issue using the [Feature Request template](.github/ISSUE_TEMPLATE/feature_request.md).
- Describe the use case and why it would be valuable.

### Pull Requests

1. Fork the repository and create your branch from `main`.
2. Install development dependencies: `pip install -e ".[dev]"`
3. Write or update tests for your changes.
4. Ensure all tests pass: `pytest`
5. Run code formatting: `ruff check . && ruff format .`
6. Run type checking (if applicable): `mypy src/`
7. Submit a pull request using the [PR template](.github/PULL_REQUEST_TEMPLATE.md).

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_GITHUB_USERNAME/pycie.git
cd pycie

# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run linting
ruff check src/ tests/
ruff format src/ tests/ --check
```

## Coding Standards

- **Formatting**: Follow `ruff format` style (compatible with black).
- **Linting**: Pass `ruff check` with no errors.
- **Type Hints**: Use type annotations for all public APIs.
- **Docstrings**: Google-style docstrings for all public functions and classes.
- **Tests**: Every new feature must include corresponding tests.

## Commit Message Convention

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add PCMCI time-series causal discovery
fix: handle empty graphs in d-separation check
docs: update quick start guide
test: add bootstrap confidence interval tests
refactor: simplify PC algorithm skeleton discovery
```

## Release Process

1. Version bumps follow [Semantic Versioning](https://semver.org/).
2. Update `CHANGELOG.md` with the new version and changes.
3. Create a GitHub Release with auto-generated notes.
4. The release workflow will publish to PyPI automatically.
