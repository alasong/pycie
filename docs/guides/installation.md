# Installation Guide

## Requirements

- Python 3.9 or higher
- pip

## Install from PyPI

The recommended way to install PyCIE is from PyPI:

```bash
pip install pycie
```

## Install from Source

```bash
git clone https://github.com/song/pycie.git
cd pycie
pip install -e .
```

## Development Installation

If you plan to contribute to PyCIE, install with development dependencies:

```bash
pip install -e ".[dev]"
```

This installs:
- **pytest** - Unit testing framework
- **pytest-cov** - Coverage reporting
- **ruff** - Fast Python linter and formatter
- **mypy** - Static type checker

## Documentation Installation

To build the documentation locally:

```bash
pip install -e ".[docs]"
cd docs
make html
```

The documentation will be available at `docs/_build/html/index.html`.

## Verifying Installation

```python
import pycie
print(pycie.__version__)
```

This should output `0.1.0`.
