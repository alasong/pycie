"""Multi-Effect Estimation

Estimate causal effects for multiple treatment-outcome pairs simultaneously,
and estimate nonlinear dose-response curves.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Set, Tuple, Union

from .types import CausalGraph, CausalEffect, AdjustmentSet
from .parameter_estimator import ParameterEstimator, _build_design_matrix

logger = logging.getLogger(__name__)


def estimate_multi_effect(
    graph: CausalGraph,
    treatments: List[str],
    outcomes: List[str],
    data: pd.DataFrame,
    adjustment_set: Optional[Set[str]] = None,
    method: str = "MLE",
) -> Dict[Tuple[str, str], CausalEffect]:
    """Estimate causal effects for multiple treatment-outcome pairs simultaneously.

    For each (treatment, outcome) pair, identifies a valid adjustment set (if not
    provided) and estimates the causal effect using the specified method.

    Also computes a joint effect estimate via multivariate regression when there
    are multiple treatments and a single outcome.

    Args:
        graph: causal graph
        treatments: list of treatment variable names
        outcomes: list of outcome variable names
        data: observational data
        adjustment_set: shared adjustment set. If None, identified per pair.
        method: estimation method ('MLE', 'Bayesian')

    Returns:
        Dict mapping (treatment, outcome) tuples to CausalEffect objects.
        When len(treatments) > 1 and len(outcomes) == 1, also includes a
        ('__joint__', outcome) entry with the multivariate joint effect.

    Raises:
        ValueError: if any treatment or outcome is not in the graph nodes,
            or if a valid adjustment set cannot be identified for a pair.
    """
    from .backdoor import BackdoorCriterion

    _validate_variables(graph, treatments + outcomes)

    estimator = ParameterEstimator(graph)
    backdoor = BackdoorCriterion(graph)
    results: Dict[Tuple[str, str], CausalEffect] = {}

    for treatment in treatments:
        for outcome in outcomes:
            if treatment == outcome:
                logger.warning(
                    "Skipping pair (%s, %s): treatment equals outcome",
                    treatment, outcome,
                )
                continue

            # Use shared adjustment set or identify per pair
            pair_adj = adjustment_set
            if pair_adj is None:
                adj_result = backdoor.identify_adjustment_set(treatment, outcome)
                if adj_result is None:
                    logger.warning(
                        "Cannot identify adjustment set for (%s, %s), skipping",
                        treatment, outcome,
                    )
                    continue
                pair_adj = set(adj_result.variables)

            effect = estimator.estimate_effect(
                treatment, outcome, data, method=method, adjustment_set=pair_adj
            )
            results[(treatment, outcome)] = effect

    # Compute joint effect: multivariate regression when multiple treatments, single outcome
    if len(treatments) > 1 and len(outcomes) == 1:
        outcome = outcomes[0]
        joint_effect = _estimate_joint_effect(
            graph, treatments, outcome, data, adjustment_set
        )
        if joint_effect is not None:
            results[("__joint__", outcome)] = joint_effect

    return results


def estimate_dose_response(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    adjustment_set: Optional[Set[str]] = None,
    n_doses: int = 10,
    method: str = "MLE",
) -> List[Tuple[float, float, float]]:
    """Estimate causal effect at multiple dose levels of the treatment.

    Fits a regression model with polynomial terms of the treatment variable
    to capture nonlinear dose-response relationships, then evaluates the
    marginal effect at equally-spaced dose levels across the observed range.

    Args:
        graph: causal graph
        treatment: treatment variable name
        outcome: outcome variable name
        data: observational data
        adjustment_set: adjustment set. If None, identified automatically.
        n_doses: number of dose levels to evaluate (default 10)
        method: estimation method (currently only 'MLE' supported)

    Returns:
        List of (dose_value, marginal_effect, standard_error) tuples,
        sorted by dose_value.

    Raises:
        ValueError: if treatment or outcome is not in the graph, or if
            no valid adjustment set can be identified.
    """
    _validate_variables(graph, [treatment, outcome])

    # Identify adjustment set
    if adjustment_set is None:
        from .backdoor import BackdoorCriterion
        backdoor = BackdoorCriterion(graph)
        adj_result = backdoor.identify_adjustment_set(treatment, outcome)
        if adj_result is None:
            raise ValueError("Cannot identify a valid adjustment set")
        adjustment_set = set(adj_result.variables)

    # Fit a polynomial regression: Y ~ poly(T, degree=2) + Z
    degree = 2
    t_min = data[treatment].min()
    t_max = data[treatment].max()
    dose_values = np.linspace(t_min, t_max, n_doses)

    # Build design matrix with polynomial treatment terms
    y = data[outcome].values
    X = _build_dose_design_matrix(data, treatment, adjustment_set, degree=degree)

    # Least squares estimation
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)

    # Compute standard errors
    n = len(data)
    y_pred = X @ beta
    residual_sum = np.sum((y - y_pred) ** 2)
    df = n - len(beta)
    p = X.shape[1]

    if df > 0:
        sigma2 = residual_sum / df
        xtx = X.T @ X
        try:
            var_beta = sigma2 * np.linalg.solve(xtx, np.eye(xtx.shape[0]))
        except np.linalg.LinAlgError:
            var_beta = sigma2 * np.linalg.pinv(xtx)
    else:
        # Degenerate case: return zero SE
        var_beta = np.zeros((p, p))

    # The marginal effect of treatment at dose t is:
    # dY/dT = beta_T + 2 * beta_T2 * t   (for degree=2 polynomial)
    beta_t = beta[1]       # linear treatment coefficient
    beta_t2 = beta[2]      # quadratic treatment coefficient

    # Variance of marginal effect: Var(beta_T + 2*t*beta_T2)
    # = Var(beta_T) + 4*t^2*Var(beta_T2) + 4*t*Cov(beta_T, beta_T2)
    var_b_t = var_beta[1, 1]
    var_b_t2 = var_beta[2, 2]
    cov_b_t_t2 = var_beta[1, 2]

    results: List[Tuple[float, float, float]] = []
    for dose in dose_values:
        marginal_effect = beta_t + 2.0 * beta_t2 * dose
        se = np.sqrt(var_b_t + 4.0 * dose ** 2 * var_b_t2 + 4.0 * dose * cov_b_t_t2)
        results.append((float(dose), float(marginal_effect), float(se)))

    return results


# ---------------------------------------------------------------------------
# Module-level convenience functions (no graph required)
# ---------------------------------------------------------------------------

def multi_effect(
    treatments: List[str],
    outcomes: List[str],
    data: pd.DataFrame,
    graph: Optional[CausalGraph] = None,
    adjustment_set: Optional[Set[str]] = None,
    method: str = "MLE",
) -> Dict[Tuple[str, str], CausalEffect]:
    """Convenience function: estimate multi-effects without explicitly creating a graph.

    When graph is None, uses an empty adjustment set (no adjustment).
    When graph is provided, delegates to estimate_multi_effect.
    """
    if graph is not None:
        return estimate_multi_effect(
            graph, treatments, outcomes, data,
            adjustment_set=adjustment_set, method=method,
        )

    # No graph: simple regression without adjustment
    results: Dict[Tuple[str, str], CausalEffect] = {}
    for treatment in treatments:
        for outcome in outcomes:
            if treatment == outcome:
                continue
            effect, se, ci = _simple_regression_effect(
                treatment, outcome, data, set()
            )
            results[(treatment, outcome)] = CausalEffect(
                treatment=treatment,
                outcome=outcome,
                estimate=effect,
                standard_error=se,
                confidence_interval=ci,
                identification_method="no_graph",
                adjustment_set=AdjustmentSet(
                    variables=[],
                    satisfies_backdoor=False,
                    satisfies_frontdoor=False,
                ),
                estimation_method=method,
                sample_size=len(data),
            )
    return results


def dose_response(
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    graph: Optional[CausalGraph] = None,
    adjustment_set: Optional[Set[str]] = None,
    n_doses: int = 10,
) -> List[Tuple[float, float, float]]:
    """Convenience function: estimate dose-response without explicitly creating a graph.

    When graph is None, uses an empty adjustment set.
    When graph is provided, delegates to estimate_dose_response.
    """
    if graph is not None:
        return estimate_dose_response(
            graph, treatment, outcome, data,
            adjustment_set=adjustment_set, n_doses=n_doses,
        )

    # No graph: fit polynomial regression without adjustment
    return _dose_response_no_graph(treatment, outcome, data, n_doses)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_variables(graph: CausalGraph, variables: List[str]) -> None:
    """Raise ValueError if any variable is not in the graph."""
    node_set = set(graph.nodes)
    for v in variables:
        if v not in node_set:
            raise ValueError(f"Variable '{v}' not found in graph nodes")


def _estimate_joint_effect(
    graph: CausalGraph,
    treatments: List[str],
    outcome: str,
    data: pd.DataFrame,
    adjustment_set: Optional[Set[str]],
) -> Optional[CausalEffect]:
    """Estimate joint causal effect of multiple treatments on a single outcome.

    Uses multivariate regression: Y ~ T1 + T2 + ... + Z
    Returns a CausalEffect with treatment='__joint__', encoding all coefficients.
    """
    from .backdoor import BackdoorCriterion

    # Union of per-treatment adjustment sets if not provided
    if adjustment_set is None:
        backdoor = BackdoorCriterion(graph)
        all_adj: Set[str] = set()
        for t in treatments:
            adj_result = backdoor.identify_adjustment_set(t, outcome)
            if adj_result:
                all_adj |= set(adj_result.variables)
        adjustment_set = all_adj

    n = len(data)
    y = data[outcome].values

    # Design matrix: [1, T1, T2, ..., Z1, Z2, ...]
    cols = [np.ones(n)]
    for t in treatments:
        cols.append(data[t].values)
    if adjustment_set:
        cols.append(data[list(adjustment_set)].values)
    X = np.column_stack(cols)

    beta, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

    # Compute SEs for treatment coefficients (indices 1..len(treatments))
    y_pred = X @ beta
    residual_sum = np.sum((y - y_pred) ** 2)
    df = n - len(beta)
    p = X.shape[1]

    if df > 0:
        sigma2 = residual_sum / df
        xtx = X.T @ X
        try:
            var_beta = sigma2 * np.linalg.solve(xtx, np.eye(xtx.shape[0]))
        except np.linalg.LinAlgError:
            var_beta = sigma2 * np.linalg.pinv(xtx)
    else:
        var_beta = np.zeros((p, p))

    # Aggregate: average effect across treatments (simple summary)
    treatment_effects = beta[1:len(treatments) + 1]
    joint_estimate = float(np.mean(treatment_effects))

    # SE of the mean: sqrt(sum(var_i) + 2*sum(cov_ij)) / n_treatments
    nt = len(treatments)
    var_sum = 0.0
    for i in range(1, nt + 1):
        for j in range(1, nt + 1):
            var_sum += var_beta[i, j]
    joint_se = float(np.sqrt(var_sum) / nt)

    from scipy import stats
    z = stats.norm.ppf(0.975)
    ci = (joint_estimate - z * joint_se, joint_estimate + z * joint_se)

    return CausalEffect(
        treatment="__joint__",
        outcome=outcome,
        estimate=joint_estimate,
        standard_error=joint_se,
        confidence_interval=ci,
        identification_method="backdoor",
        adjustment_set=AdjustmentSet(
            variables=list(adjustment_set),
            satisfies_backdoor=True,
            satisfies_frontdoor=False,
        ),
        estimation_method="MLE",
        sample_size=n,
    )


def _build_dose_design_matrix(
    data: pd.DataFrame,
    treatment: str,
    adjustment_set: Set[str],
    degree: int = 2,
) -> np.ndarray:
    """Build design matrix with polynomial treatment terms.

    Columns: [1, T, T^2, ..., T^degree, Z1, Z2, ...]
    """
    n = len(data)
    cols: List[np.ndarray] = [np.ones(n)]
    t_vals = data[treatment].values
    for d in range(1, degree + 1):
        cols.append(t_vals ** d)
    if adjustment_set:
        cols.append(data[list(adjustment_set)].values)
    return np.column_stack(cols)


def _simple_regression_effect(
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    adjustment_set: Set[str],
) -> Tuple[float, float, Tuple[float, float]]:
    """Simple regression-based effect estimation (no graph needed)."""
    from scipy import stats

    n = len(data)
    y = data[outcome].values
    X = _build_design_matrix(data, treatment, adjustment_set)

    beta, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
    effect = beta[1]

    y_pred = X @ beta
    residual_sum = np.sum((y - y_pred) ** 2)
    df = n - len(beta)

    if df > 0:
        sigma2 = residual_sum / df
        xtx = X.T @ X
        try:
            var_beta = sigma2 * np.linalg.solve(xtx, np.eye(xtx.shape[0]))
        except np.linalg.LinAlgError:
            var_beta = sigma2 * np.linalg.pinv(xtx)
        se = float(np.sqrt(var_beta[1, 1]))
    else:
        se = 0.0

    z = stats.norm.ppf(0.975)
    ci = (effect - z * se, effect + z * se)
    return effect, se, ci


def _dose_response_no_graph(
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    n_doses: int = 10,
) -> List[Tuple[float, float, float]]:
    """Dose-response estimation without a causal graph (no adjustment)."""
    degree = 2
    t_min = data[treatment].min()
    t_max = data[treatment].max()
    dose_values = np.linspace(t_min, t_max, n_doses)

    y = data[outcome].values
    n = len(data)

    # Design matrix: [1, T, T^2]
    t_vals = data[treatment].values
    X = np.column_stack([np.ones(n), t_vals, t_vals ** 2])

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    y_pred = X @ beta
    residual_sum = np.sum((y - y_pred) ** 2)
    df = n - len(beta)
    p = X.shape[1]

    if df > 0:
        sigma2 = residual_sum / df
        xtx = X.T @ X
        try:
            var_beta = sigma2 * np.linalg.solve(xtx, np.eye(xtx.shape[0]))
        except np.linalg.LinAlgError:
            var_beta = sigma2 * np.linalg.pinv(xtx)
    else:
        var_beta = np.zeros((p, p))

    beta_t = beta[1]
    beta_t2 = beta[2]
    var_b_t = var_beta[1, 1]
    var_b_t2 = var_beta[2, 2]
    cov_b_t_t2 = var_beta[1, 2]

    results: List[Tuple[float, float, float]] = []
    for dose in dose_values:
        marginal_effect = beta_t + 2.0 * beta_t2 * dose
        se = np.sqrt(var_b_t + 4.0 * dose ** 2 * var_b_t2 + 4.0 * dose * cov_b_t_t2)
        results.append((float(dose), float(marginal_effect), float(se)))

    return results
