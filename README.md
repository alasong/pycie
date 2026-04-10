# PyCIE - Python Causal Inference Engine

[![PyPI version](https://img.shields.io/pypi/v/pycie.svg)](https://pypi.org/project/pycie/)
[![Python versions](https://img.shields.io/pypi/pyversions/pycie.svg)](https://pypi.org/project/pycie/)
[![CI](https://github.com/song/pycie/actions/workflows/ci.yml/badge.svg)](https://github.com/song/pycie/actions/workflows/ci.yml)
[![Codecov](https://codecov.io/gh/song/pycie/branch/main/graph/badge.svg)](https://codecov.io/gh/song/pycie)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A standalone causal inference engine implementing Judea Pearl's causal inference framework, from automated causal discovery to do-calculus, counterfactual reasoning, and heterogeneous treatment effect estimation.

## Features

### Causal Discovery (from observational data)
- **PC Algorithm**: Skeleton discovery with conditional independence tests (Fisher Z, mutual information)
- **Stable-PC**: Order-invariant skeleton discovery (Colombo & Maathuis 2014)
- **FCI Algorithm**: Handles latent confounders, outputs Partial Ancestral Graphs
- **Nonlinear Independence**: HSIC and Distance Correlation for detecting nonlinear dependencies

### Causal Effect Identification
- **Backdoor Criterion**: Minimal adjustment set identification via d-separation
- **Frontdoor Criterion**: Identification when backdoor is blocked by unobserved confounders
- **Instrumental Variables**: 2SLS with automatic IV identification from causal graph
- **Propensity Scores**: IPTW weighting, nearest-neighbor matching with balance diagnostics

### Causal Effect Estimation
- **MLE + Bootstrap**: Maximum likelihood estimation with bootstrap confidence intervals
- **Double/Debiased ML**: Orthogonalized DML with K-fold cross-fitting
- **Meta-Learners**: S-Learner, T-Learner, X-Learner for heterogeneous treatment effects
- **Multi-Effect**: Multiple treatment-outcome pairs, dose-response curves

### Causal Reasoning (SCM)
- **Structural Causal Models**: DAGs with structural equations and noise terms
- **Intervention (do-calculus)**: Estimate `P(Y | do(X=x))` by cutting causal edges
- **Counterfactuals**: Abduction-action-prediction for "what would have happened"
- **Causal Explanation**: Why-queries with causal chain tracing

### Validation & Analysis
- **Refutation Tests**: Placebo treatment, random common cause, subset validation
- **Sensitivity Analysis**: Robustness value to unobserved confounding (Cinelli-Hazlett)
- **Mediation Analysis**: NDE/NIE decomposition with Sobel standard errors
- **Graph Utilities**: Structural Hamming Distance, skeleton precision/recall/F1, Markov blanket
- **Synthetic Data**: Linear SCMs with configurable effects and noise
- **Graph Serialization**: JSON round-trip save/load with version metadata

## Installation

### From PyPI

```bash
pip install pycie
```

### From Source

```bash
git clone https://github.com/song/pycie.git
cd pycie
pip install -e .
```

### Development Setup

```bash
pip install -e ".[dev]"
```

## Quick Start

### Causal Discovery from Data

```python
import numpy as np
import pandas as pd
from pycie import pc_algorithm

# Generate observational data
np.random.seed(42)
n = 500
W = np.random.randn(n)
X = 0.6 * W + np.random.randn(n) * 0.4
Y = 0.5 * X + 0.3 * W + np.random.randn(n) * 0.3

data = pd.DataFrame({'W': W, 'X': X, 'Y': Y})

# Discover causal structure
result = pc_algorithm(data, alpha=0.05, max_depth=2)
print(f"Discovered {len(result.graph.edges)} causal edges")
```

### Causal Reasoning with SCM

```python
from pycie import CausalModel, CausalRelation, CausalRelationType, Intervention

# Build causal model
model = CausalModel("education_outcome")
model.add_causal_relation(CausalRelation(
    cause="study_time", effect="knowledge",
    relation_type=CausalRelationType.DIRECT, strength=0.8
))
model.add_causal_relation(CausalRelation(
    cause="knowledge", effect="exam_score",
    relation_type=CausalRelationType.DIRECT, strength=0.7
))

# Intervene: what if we increase study time?
result = model.intervene(Intervention("study_time", 10))
print(f"Predicted exam_score: {result['exam_score']}")
```

See [examples/](examples/) for more demonstrations including IV estimation, refutation tests, and propensity score methods.

## Architecture

```
src/pycie/
├── causal_discovery/              # Causal discovery from data
│   ├── types.py                   # Core data types (CausalGraph, CausalEdge, etc.)
│   ├── pc_algorithm.py            # PC algorithm for causal structure learning
│   ├── stable_pc.py               # Stable-PC (order-invariant) algorithm
│   ├── fci_algorithm.py           # FCI for latent confounders (PAG output)
│   ├── independence_test.py       # Conditional independence tests (Fisher's z, HSIC, DistCorr)
│   ├── backdoor.py                # Backdoor & frontdoor criterion, d-separation
│   ├── iv_estimator.py            # IV / 2SLS estimation with instrument identification
│   ├── propensity_score.py        # IPTW, matching, balance diagnostics
│   ├── dml_estimator.py           # Double/Debiased ML with cross-fitting
│   ├── meta_learners.py           # S/T/X-Learner for heterogeneous treatment effects
│   ├── multi_effect.py            # Multi-pair estimation + dose-response curves
│   ├── mediation.py               # NDE/NIE decomposition, Sobel SE
│   ├── sensitivity.py             # Sensitivity to unobserved confounding
│   ├── refute.py                  # Refutation tests (placebo, RCC, subset)
│   ├── graph_utils.py             # SHD, skeleton P/R, edge F1, Markov blanket
│   ├── data_generators.py         # Synthetic data with known causal structure
│   ├── serialization.py           # JSON round-trip save/load for causal graphs
│   └── parameter_estimator.py     # Causal effect estimation with bootstrapping
├── causal_reasoning/              # Causal reasoning engine (SCM)
│   └── __init__.py                # CausalModel, CausalReasoner, SCM
└── __init__.py                    # Package entry point
```

## Documentation

- [API Reference](https://song.github.io/pycie/) (coming soon)
- [Contributing Guide](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
- [Security Policy](SECURITY.md)

## Comparison with Existing Libraries

| Feature | PyCIE | DoWhy | CausalML | causal-learn |
|---------|-----|-------|----------|-------------|
| Causal Discovery | PC + Stable-PC + FCI | Limited | No | Strong (PC, FCI, etc.) |
| Do-Calculus | Yes | Yes | No | No |
| Counterfactuals (SCM) | Yes | Limited | Limited | No |
| Backdoor Criterion | Yes | Yes | No | Yes |
| Frontdoor Criterion | Yes | Yes | No | No |
| IV Estimation (2SLS) | Yes + auto-identify | Yes | No | No |
| Propensity Scores | IPTW + Matching + Balance | Yes | Yes | No |
| Double ML | Yes | No (EconML) | Yes | No |
| Meta-Learners (S/T/X) | Yes | No | Yes | No |
| Refutation Tests | Yes | Yes | No | No |
| Sensitivity Analysis | Yes (Cinelli-Hazlett) | Yes | No | No |
| Mediation (NDE/NIE) | Yes | Yes | No | No |
| Nonlinear Independence | HSIC + DistCorr | No | No | Yes |
| Dose-Response Curves | Yes | No | No | No |
| Graph Utilities | SHD, P/R, F1, Markov | No | No | Yes |
| Synthetic Data | Yes (SCM-based) | Limited | Yes | Yes |
| Graph Serialization | JSON | No | No | No |
| LLM Integration | Planned | No | No | No |

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full development plan.

Completed in v0.1.x:
- [x] PC + Stable-PC + FCI causal discovery
- [x] IV Estimation (2SLS) with instrument identification
- [x] Double ML, Propensity Scores (IPTW + Matching)
- [x] Meta-Learners (S/T/X) for heterogeneous treatment effects
- [x] Refutation Tests and Sensitivity Analysis
- [x] Mediation Analysis (NDE/NIE decomposition)
- [x] Nonlinear Independence Tests (HSIC, Distance Correlation)
- [x] Graph Utilities and Synthetic Data Generators
- [x] Front-door criterion estimation
- [x] Dose-response curves
- [x] Graph serialization (JSON round-trip)

Upcoming:
- [ ] LLM-assisted causal discovery (domain knowledge injection)
- [ ] Natural language interface for causal queries
- [ ] Benchmark test suite for causal reasoning accuracy
- [ ] Time-series causal discovery (PCMCI)

## Contributing

Contributions are welcome! Please read the [Contributing Guide](CONTRIBUTING.md) for details on how to submit pull requests, report issues, and set up the development environment.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use PyCIE in your research, please cite:

```bibtex
@software{cie2026,
  title = {PyCIE - Python Causal Inference Engine},
  author = {PyCIE Contributors},
  year = {2026},
  url = {https://github.com/song/pycie},
  version = {0.1.0},
  license = {MIT}
}
```
