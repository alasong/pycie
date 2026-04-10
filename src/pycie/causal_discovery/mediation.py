"""Mediation Analysis

Implements causal mediation analysis based on the Baron & Kenny / Imai framework:

- Natural Direct Effect (NDE): effect of treatment on outcome not through mediator
- Natural Indirect Effect (NIE): effect of treatment on outcome that goes through mediator
- Total Effect = NDE + NIE

Example:
    >>> result = estimate_mediation("T", "M", "Y", data, confounders={"Z"})
    >>> print(result["total_effect"])
    >>> print(result["proportion_mediated"])
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


def _ols_with_se(
    y: np.ndarray,
    X: np.ndarray,
    coef_index: int,
) -> Tuple[float, float, Tuple[float, float]]:
    """Run OLS and return estimate, standard error, and 95% CI for a specific coefficient.

    Args:
        y: response vector of shape (n,).
        X: design matrix of shape (n, p).
        coef_index: index of the coefficient of interest.

    Returns:
        (estimate, standard_error, (ci_lower, ci_upper))
    """
    n, p = X.shape

    # Least squares
    beta, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

    estimate = beta[coef_index]

    if n <= p:
        return estimate, 0.0, (estimate, estimate)

    # Standard error
    y_pred = X @ beta
    residual_sum = np.sum((y - y_pred) ** 2)
    df = n - p

    if df <= 0:
        return estimate, 0.0, (estimate, estimate)

    sigma2 = residual_sum / df
    xtx = X.T @ X
    try:
        var_beta = sigma2 * np.linalg.solve(xtx, np.eye(p))
    except np.linalg.LinAlgError:
        var_beta = sigma2 * np.linalg.pinv(xtx)

    se = np.sqrt(max(var_beta[coef_index, coef_index], 0.0))

    z = stats.norm.ppf(0.975)
    ci = (estimate - z * se, estimate + z * se)

    return estimate, se, ci


def _build_design_matrix(
    data: pd.DataFrame,
    primary: str,
    covariates: List[str],
) -> np.ndarray:
    """Build design matrix with constant, primary variable, and covariates.

    Args:
        data: observational data.
        primary: name of the primary predictor variable.
        covariates: list of covariate column names.

    Returns:
        Design matrix of shape (n, 2 + len(covariates)).
    """
    n = len(data)
    cols = [np.ones(n), data[primary].values]
    if covariates:
        cols.append(data[covariates].values)
    return np.column_stack(cols)


def estimate_mediation(
    treatment: str,
    mediator: str,
    outcome: str,
    data: pd.DataFrame,
    confounders: Optional[Set[str]] = None,
    confidence_level: float = 0.95,
) -> Dict[str, object]:
    """Estimate causal mediation effects using the Baron & Kenny / Imai decomposition.

    The mediation model:

        M = alpha_1 + beta_a * T + gamma_a * C + eps_1
        Y = alpha_2 + beta_b * T + beta_c * M + gamma_b * C + eps_2

    Where:
        - beta_a: effect of treatment on mediator (path a)
        - beta_c: effect of mediator on outcome controlling for treatment (path b)
        - beta_b: direct effect of treatment on outcome (NDE)
        - beta_a * beta_c: indirect effect (NIE)

    Decomposition:
        Natural Direct Effect (NDE) = beta_b
        Natural Indirect Effect (NIE) = beta_a * beta_c
        Total Effect = NDE + NIE

    Args:
        treatment: name of the treatment variable column.
        mediator: name of the mediator variable column.
        outcome: name of the outcome variable column.
        data: pandas DataFrame with all variables as columns.
        confounders: optional set of confounder variable names to adjust for.
        confidence_level: confidence level for intervals (default 0.95).

    Returns:
        Dictionary with keys:
            - total_effect: total causal effect of treatment on outcome
            - direct_effect (NDE): effect not through mediator
            - indirect_effect (NIE): effect through mediator
            - path_a: effect of treatment on mediator
            - path_b: effect of mediator on outcome (controlling for treatment)
            - path_a_se, path_b_se: standard errors
            - path_a_ci, path_b_ci: confidence intervals
            - total_effect_se, direct_effect_se, indirect_effect_se
            - total_effect_ci, direct_effect_ci, indirect_effect_ci
            - proportion_mediated: indirect_effect / total_effect (NaN if total_effect ~ 0)
            - n: sample size
    """
    if confounders is None:
        confounders = set()

    confounder_list = sorted(confounders)

    # Validate inputs
    required = [treatment, mediator, outcome] + confounder_list
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing columns in data: {missing}")

    n = len(data)
    if n == 0:
        raise ValueError("Data is empty")

    # --- Model 1: Mediator on Treatment (+ confounders) ---
    # M = alpha_1 + beta_a * T + gamma_a * C + eps_1
    X_mediator = _build_design_matrix(data, treatment, confounder_list)
    y_mediator = data[mediator].values
    path_a, path_a_se, path_a_ci = _ols_with_se(y_mediator, X_mediator, coef_index=1)

    # --- Model 2: Outcome on Treatment + Mediator (+ confounders) ---
    # Y = alpha_2 + beta_b * T + beta_c * M + gamma_b * C + eps_2
    # Design: [1, T, M, C...]
    X_outcome_cols = [np.ones(n), data[treatment].values, data[mediator].values]
    if confounder_list:
        X_outcome_cols.append(data[confounder_list].values)
    X_outcome = np.column_stack(X_outcome_cols)
    y_outcome = data[outcome].values

    # beta_b = direct effect (coef_index=1, treatment)
    direct_effect, direct_effect_se, direct_effect_ci = _ols_with_se(
        y_outcome, X_outcome, coef_index=1
    )

    # beta_c = effect of mediator on outcome (coef_index=2, mediator)
    path_b, path_b_se, path_b_ci = _ols_with_se(
        y_outcome, X_outcome, coef_index=2
    )

    # --- Model 3: Total effect model (Outcome on Treatment only, no mediator) ---
    # Y = alpha_3 + total_effect * T + gamma_c * C + eps_3
    X_total = _build_design_matrix(data, treatment, confounder_list)
    total_effect, total_effect_se, total_effect_ci = _ols_with_se(
        y_outcome, X_total, coef_index=1
    )

    # --- Decomposition ---
    indirect_effect = path_a * path_b

    # Sobel standard error for indirect effect: SE(a*b) = sqrt(a^2 * SE_b^2 + b^2 * SE_a^2)
    indirect_effect_se = np.sqrt(
        path_a ** 2 * path_b_se ** 2 + path_b ** 2 * path_a_se ** 2
    )

    z = stats.norm.ppf(0.5 + confidence_level / 2)
    indirect_effect_ci = (
        indirect_effect - z * indirect_effect_se,
        indirect_effect + z * indirect_effect_se,
    )

    # Proportion mediated
    if abs(total_effect) < total_effect_se * 2:
        proportion_mediated = float("nan")
    else:
        proportion_mediated = indirect_effect / total_effect

    logger.info(
        "Mediation analysis: TE=%.3f, NDE=%.3f, NIE=%.3f, prop_med=%.3f",
        total_effect, direct_effect, indirect_effect, proportion_mediated,
    )

    return {
        "total_effect": total_effect,
        "direct_effect": direct_effect,
        "indirect_effect": indirect_effect,
        "path_a": path_a,
        "path_b": path_b,
        "path_a_se": path_a_se,
        "path_b_se": path_b_se,
        "path_a_ci": path_a_ci,
        "path_b_ci": path_b_ci,
        "total_effect_se": total_effect_se,
        "direct_effect_se": direct_effect_se,
        "indirect_effect_se": indirect_effect_se,
        "total_effect_ci": total_effect_ci,
        "direct_effect_ci": direct_effect_ci,
        "indirect_effect_ci": indirect_effect_ci,
        "proportion_mediated": proportion_mediated,
        "n": n,
    }


def decompose_total_effect(
    treatment: str,
    mediator: str,
    outcome: str,
    data: pd.DataFrame,
    confounders: Optional[Set[str]] = None,
) -> Dict[str, float]:
    """Decompose total effect into Natural Direct Effect (NDE) and Natural Indirect Effect (NIE).

    This is a convenience wrapper around estimate_mediation that returns only
    the core decomposition values.

    The decomposition follows: Total Effect = NDE + NIE

    Where:
        - NDE (Natural Direct Effect): effect of treatment on outcome not through mediator
        - NIE (Natural Indirect Effect): effect of treatment on outcome through mediator

    Args:
        treatment: treatment variable name.
        mediator: mediator variable name.
        outcome: outcome variable name.
        data: pandas DataFrame.
        confounders: optional set of confounder variables.

    Returns:
        Dictionary with keys: total_effect, nde, nie, proportion_mediated
    """
    result = estimate_mediation(treatment, mediator, outcome, data, confounders)
    return {
        "total_effect": result["total_effect"],
        "nde": result["direct_effect"],
        "nie": result["indirect_effect"],
        "proportion_mediated": result["proportion_mediated"],
    }


# Module-level convenience alias
mediation_analysis = estimate_mediation
