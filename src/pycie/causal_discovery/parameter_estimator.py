"""Parameter Estimation Module

Implements statistical estimation of causal effects: MLE, Bootstrap, Bayesian estimation.
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Optional, Set, Tuple, Callable, TYPE_CHECKING
from dataclasses import dataclass
from itertools import combinations

from .types import (
    CausalGraph, CausalEffect, AdjustmentSet
)
from .backdoor import BackdoorCriterion

logger = logging.getLogger(__name__)


class ParameterEstimator:
    """Causal parameter estimator

    Estimates causal effects and their uncertainty.

    Supported methods:
    - MLE: Maximum likelihood estimation
    - Bootstrap: Bootstrap confidence intervals
    - Bayesian: Bayesian estimation

    Example:
        >>> estimator = ParameterEstimator(graph)
        >>> effect = estimator.estimate_effect("treatment", "outcome", data)
        >>> print(effect)
    """

    def __init__(self, graph: CausalGraph):
        """Initialize

        Args:
            graph: causal graph
        """
        self.graph = graph
        self.backdoor = BackdoorCriterion(graph)

    def estimate_effect(
        self,
        treatment: str,
        outcome: str,
        data: pd.DataFrame,
        method: str = "MLE",
        adjustment_set: Optional[Set[str]] = None
    ) -> CausalEffect:
        """Estimate causal effect

        Args:
            treatment: intervention variable
            outcome: outcome variable
            data: observational data
            method: estimation method ('MLE', 'Bayesian')
            adjustment_set: adjustment set, auto-identified if None

        Returns:
            CausalEffect
        """
        # Auto-identify adjustment set
        if adjustment_set is None:
            adj_result = self.backdoor.identify_adjustment_set(treatment, outcome)
            if adj_result is None:
                raise ValueError("Cannot identify a valid adjustment set")
            adjustment_set = set(adj_result.variables)

        # Estimate causal effect using adjustment formula
        if method == "MLE":
            effect, se, ci = self._estimate_mle(
                treatment, outcome, adjustment_set, data
            )
        elif method == "Bayesian":
            effect, se, ci = self._estimate_bayesian(
                treatment, outcome, adjustment_set, data
            )
        else:
            raise ValueError(f"Unknown estimation method: {method}")

        return CausalEffect(
            treatment=treatment,
            outcome=outcome,
            estimate=effect,
            standard_error=se,
            confidence_interval=ci,
            identification_method="backdoor",
            adjustment_set=AdjustmentSet(
                variables=list(adjustment_set),
                satisfies_backdoor=True,
                satisfies_frontdoor=False
            ),
            estimation_method=method,
            sample_size=len(data)
        )

    def _estimate_mle(
        self,
        treatment: str,
        outcome: str,
        adjustment_set: Set[str],
        data: pd.DataFrame
    ) -> Tuple[float, float, Tuple[float, float]]:
        """MLE estimation of causal effect

        Uses regression adjustment:
        Y = b0 + b1*T + b2*Z + eps

        b1 is the causal effect estimate

        Args:
            treatment: intervention variable
            outcome: outcome variable
            adjustment_set: adjustment set
            data: data

        Returns:
            (estimate, standard error, confidence interval)
        """
        n = len(data)

        # Build regression matrix
        y = data[outcome].values
        X = _build_design_matrix(data, treatment, adjustment_set)

        # Least squares estimation
        beta, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

        # b1 is the causal effect (first column is constant, second is treatment)
        effect = beta[1]

        # Compute standard error
        y_pred = X @ beta
        residual_sum = np.sum((y - y_pred) ** 2)
        df = n - len(beta)

        if df > 0:
            sigma2 = residual_sum / df
            # Use solve instead of inv for numerical stability
            xtx = X.T @ X
            try:
                var_beta = sigma2 * np.linalg.solve(xtx, np.eye(xtx.shape[0]))
            except np.linalg.LinAlgError:
                var_beta = sigma2 * np.linalg.pinv(xtx)
            se = np.sqrt(var_beta[1, 1])
        else:
            se = 0.0

        # 95% confidence interval
        z = stats.norm.ppf(0.975)
        ci = (effect - z * se, effect + z * se)

        return effect, se, ci

    def _estimate_bayesian(
        self,
        treatment: str,
        outcome: str,
        adjustment_set: Set[str],
        data: pd.DataFrame
    ) -> Tuple[float, float, Tuple[float, float]]:
        """Bayesian estimation

        Normal linear regression with conjugate prior.

        Prior: beta ~ N(0, tau^2 * I)
        Posterior: beta | data ~ N(mu_post, Sigma_post)

        Args:
            treatment: intervention variable
            outcome: outcome variable
            adjustment_set: adjustment set
            data: data

        Returns:
            (posterior mean, posterior std, credible interval)
        """
        n = len(data)

        # Prior parameters
        tau2 = 10.0  # Prior variance, representing weakly informative prior

        # Build design matrix
        y = data[outcome].values
        X = _build_design_matrix(data, treatment, adjustment_set)

        p = X.shape[1]

        # Posterior distribution parameters
        prior_precision = np.eye(p) / tau2
        posterior_precision = prior_precision + X.T @ X
        # Use solve instead of inv for numerical stability
        try:
            posterior_cov = np.linalg.solve(
                posterior_precision, np.eye(posterior_precision.shape[0])
            )
        except np.linalg.LinAlgError:
            posterior_cov = np.linalg.pinv(posterior_precision)

        # Posterior mean
        posterior_mean = posterior_cov @ (X.T @ y)

        # Causal effect is b1
        effect = posterior_mean[1]
        se = np.sqrt(posterior_cov[1, 1])

        # 95% credible interval
        z = stats.norm.ppf(0.975)
        ci = (effect - z * se, effect + z * se)

        return effect, se, ci

    def bootstrap_confidence_interval(
        self,
        treatment: str,
        outcome: str,
        data: pd.DataFrame,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        adjustment_set: Optional[Set[str]] = None,
        random_state: Optional[int] = None
    ) -> Tuple[float, Tuple[float, float]]:
        """Bootstrap confidence interval

        Estimates confidence interval for causal effect via resampling.

        Args:
            treatment: intervention variable
            outcome: outcome variable
            data: data
            n_bootstrap: number of bootstrap iterations
            confidence_level: confidence level
            adjustment_set: adjustment set
            random_state: seed for reproducibility

        Returns:
            (point estimate, confidence interval)
        """
        # Auto-identify adjustment set
        if adjustment_set is None:
            adj_result = self.backdoor.identify_adjustment_set(treatment, outcome)
            adjustment_set = set(adj_result.variables) if adj_result else set()

        # Seed RNG for reproducibility
        rng = np.random.default_rng(random_state)

        # Use only relevant columns for memory efficiency
        relevant_cols = [treatment, outcome] + list(adjustment_set)
        subset = data[relevant_cols]

        n = len(subset)
        effects = []
        n_failed = 0

        for _ in range(n_bootstrap):
            # Resample
            indices = rng.choice(n, n, replace=True)
            sample = subset.iloc[indices]

            # Estimate effect
            try:
                effect, _, _ = self._estimate_mle(
                    treatment, outcome, adjustment_set, sample
                )
                effects.append(effect)
            except (np.linalg.LinAlgError, ValueError) as e:
                n_failed += 1
                continue

        # Warn about failed bootstrap samples
        if n_failed > 0:
            n_success = n_bootstrap - n_failed
            logger.warning(
                "Bootstrap: %d/%d samples failed (%.1f%%)",
                n_failed, n_bootstrap, 100.0 * n_failed / n_bootstrap
            )

        # Raise error if too many failures
        if n_failed > n_bootstrap * 0.5:
            raise RuntimeError(
                f"Too many bootstrap samples failed: {n_failed}/{n_bootstrap} "
                f"({100.0 * n_failed / n_bootstrap:.1f}%%). "
                "Results are unreliable."
            )

        if not effects:
            raise RuntimeError("All bootstrap samples failed")

        effects = np.array(effects)

        # Point estimate (using full data)
        point_estimate, _, _ = self._estimate_mle(
            treatment, outcome, adjustment_set, data
        )

        # Percentile confidence interval
        alpha = 1 - confidence_level
        lower = np.percentile(effects, 100 * alpha / 2)
        upper = np.percentile(effects, 100 * (1 - alpha / 2))

        return point_estimate, (lower, upper)


def estimate_causal_effect(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    method: str = "MLE"
) -> CausalEffect:
    """Convenience function to estimate causal effect

    Args:
        graph: causal graph
        treatment: intervention variable
        outcome: outcome variable
        data: data
        method: estimation method

    Returns:
        CausalEffect
    """
    estimator = ParameterEstimator(graph)
    return estimator.estimate_effect(treatment, outcome, data, method)


def bootstrap_confidence_interval(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    n_bootstrap: int = 1000
) -> Tuple[float, Tuple[float, float]]:
    """Convenience function for bootstrap confidence interval

    Args:
        graph: causal graph
        treatment: intervention variable
        outcome: outcome variable
        data: data
        n_bootstrap: number of bootstrap iterations

    Returns:
        (point estimate, confidence interval)
    """
    estimator = ParameterEstimator(graph)
    return estimator.bootstrap_confidence_interval(
        treatment, outcome, data, n_bootstrap
    )


def _build_design_matrix(
    data: pd.DataFrame,
    treatment: str,
    adjustment_set: Set[str]
) -> np.ndarray:
    """Build a design matrix with constant, treatment, and adjustment variables.

    Args:
        data: observational data
        treatment: treatment variable name
        adjustment_set: set of adjustment variable names

    Returns:
        Design matrix of shape (n_samples, 2 + len(adjustment_set))
    """
    n = len(data)
    return np.column_stack([
        np.ones(n),
        data[treatment].values,
        data[list(adjustment_set)].values if adjustment_set else np.zeros((n, 0))
    ])


def compute_average_treatment_effect(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    adjustment_set: Set[str]
) -> float:
    """Compute Average Treatment Effect (ATE)

    Computes ATE using regression adjustment.

    ATE = E[Y | do(T=1)] - E[Y | do(T=0)]

    Args:
        data: data
        treatment: treatment variable (binary)
        outcome: outcome variable
        adjustment_set: adjustment set

    Returns:
        ATE estimate
    """
    n = len(data)

    # Build regression model
    y = data[outcome].values
    X = _build_design_matrix(data, treatment, adjustment_set)

    # Regression estimation
    beta = np.linalg.lstsq(X, y, rcond=None)[0]

    # ATE is the treatment coefficient
    return beta[1]
