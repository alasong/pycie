# Roadmap

This document outlines the development roadmap for PyCIE - Python Causal Inference Engine.

## Version 0.1.x (Current)

- [x] PC algorithm for causal discovery
- [x] Structural Causal Models (SCM)
- [x] Do-calculus intervention reasoning
- [x] Counterfactual reasoning (abduction-action-prediction)
- [x] Backdoor criterion and adjustment set identification
- [x] Parameter estimation with bootstrap confidence intervals
- [x] Conditional independence tests (Fisher's z-test)
- [x] D-separation checking
- [x] IV Estimation (2SLS)
- [x] Refutation Tests (placebo, random common cause, subset)
- [x] Propensity Score Methods (IPTW, matching)
- [x] Double/Debiased ML Estimator
- [x] Stable-PC Algorithm (order-invariant)
- [x] Nonlinear Independence Tests (HSIC, Distance Correlation)
- [x] Graph Utility Functions (SHD, skeleton P/R, edge F1, Markov blanket)
- [x] Synthetic Data Generators
- [x] Sensitivity Analysis (unobserved confounder, robustness value)

## Version 0.2.x

- [ ] FCI algorithm (latent confounder handling)
- [ ] Front-door criterion estimation
- [ ] Complete counterfactual reasoning (proper abduction step)
- [ ] Meek rules completion (rules 3 & 4)
- [ ] Fix mutual_information_test degrees of freedom

## Version 0.3.x

- [ ] LLM-assisted causal discovery
  - [ ] Domain knowledge injection from natural language
  - [ ] Automated confounder identification via LLM
  - [ ] Causal graph validation against domain knowledge
- [ ] Natural language interface for causal queries
  - [ ] Parse natural language causal questions
  - [ ] Auto-generate causal models from text
- [ ] Interactive causal graph visualization
  - [ ] Web-based UI for graph editing
  - [ ] Real-time intervention simulation

## Version 0.4.x

- [ ] Benchmark test suite for causal reasoning accuracy
  - [ ] Synthetic benchmark datasets
  - [ ] Comparison with DoWhy, causal-learn, CausalML
- [ ] Performance optimization
  - [ ] Parallel PC algorithm execution
  - [ ] GPU acceleration for large datasets
- [ ] Export/import causal models (JSON, GraphML, CausalML format)

## Long-term Vision

- Full implementation of Pearl's causal hierarchy (association, intervention, counterfactual)
- Integration with popular ML frameworks (scikit-learn, PyTorch)
- Support for non-parametric structural equation models
- Bayesian network integration
- Real-time causal discovery for streaming data

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to get involved. Open an issue to discuss new features before submitting a PR.
