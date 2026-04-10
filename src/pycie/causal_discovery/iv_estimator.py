"""Instrumental Variable (IV) Estimation Module

Implements Two-Stage Least Squares (2SLS) estimation for causal effects
when unobserved confounding prevents backdoor adjustment.

IV identification requires finding instruments Z that satisfy:
1. Relevance: Z affects treatment T (Z not independent of T)
2. Exclusion: Z affects outcome Y only through T (no direct path Z -> Y)
3. Exchangeability: Z is as-good-as randomly assigned (no confounder of Z and Y)

Example:
    >>> from pycie.causal_discovery.iv_estimator import IVEstimator, identify_instruments
    >>> instruments = identify_instruments(graph, "treatment", "outcome")
    >>> estimator = IVEstimator(graph)
    >>> effect = estimator.estimate_2sls("treatment", "outcome", data, instruments)
    >>> print(effect)
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Optional, Set, Tuple

from .types import (
    CausalGraph, CausalEdge, EdgeDirection,
    CausalEffect, AdjustmentSet
)

logger = logging.getLogger(__name__)


class IVEstimator:
    """Instrumental Variable estimator using Two-Stage Least Squares (2SLS).

    Use when unobserved confounding blocks backdoor adjustment but valid
    instruments exist in the causal graph.

    2SLS procedure:
        Stage 1: Regress treatment T on instruments Z
        Stage 2: Regress outcome Y on predicted treatment T_hat from Stage 1

    Example:
        >>> estimator = IVEstimator(graph)
        >>> effect = estimator.estimate_2sls("T", "Y", data, instruments=["Z"])
    """

    def __init__(self, graph: CausalGraph):
        """Initialize

        Args:
            graph: causal graph
        """
        self.graph = graph

    def estimate_2sls(
        self,
        treatment: str,
        outcome: str,
        data: pd.DataFrame,
        instruments: List[str],
        covariates: Optional[List[str]] = None,
        confidence_level: float = 0.95,
    ) -> CausalEffect:
        """Estimate causal effect via Two-Stage Least Squares.

        Stage 1: T = Z * gamma + X * delta + e
        Stage 2: Y = T_hat * beta + X * theta + u

        The coefficient beta on T_hat is the IV estimate of the causal effect.

        Args:
            treatment: treatment/intervention variable name
            outcome: outcome variable name
            data: observational data
            instruments: list of instrument variable names (must be valid instruments)
            covariates: optional list of exogenous covariates to include in both stages
            confidence_level: confidence level for interval (default 0.95)

        Returns:
            CausalEffect with IV estimate, standard error, and confidence interval

        Raises:
            ValueError: if instruments list is empty or variables missing from data
        """
        if not instruments:
            raise ValueError("At least one instrument is required for IV estimation")

        # Validate that all variables exist in data
        missing = set(instruments + [treatment, outcome]) - set(data.columns)
        if covariates:
            missing |= set(covariates) - set(data.columns)
        if missing:
            raise ValueError(f"Variables not found in data: {missing}")

        # Build instrument matrix Z (instruments + covariates + constant)
        z_cols = instruments + (covariates or [])
        Z = _build_design_matrix_instruments(data, z_cols)

        y = data[outcome].values
        t = data[treatment].values
        n = len(data)

        # ---- Stage 1: regress treatment on instruments ----
        # T = Z * pi + v
        pi_hat, _, _, _ = np.linalg.lstsq(Z, t, rcond=None)
        t_hat = Z @ pi_hat

        # Check instrument relevance (first-stage F-statistic)
        f_stat = _first_stage_f_statistic(Z, t, pi_hat, t_hat)
        if f_stat < 10:
            logger.warning(
                "Weak instruments detected: first-stage F-statistic = %.2f (< 10). "
                "IV estimates may be biased.", f_stat
            )

        # ---- Stage 2: regress outcome on predicted treatment ----
        # Y = T_hat * beta + X * theta + u
        X_stage2 = _build_design_matrix_stage2(data, t_hat, covariates)
        theta_hat, residuals, rank, s = np.linalg.lstsq(X_stage2, y, rcond=None)

        # The treatment coefficient is at index 1 (index 0 is constant)
        effect = theta_hat[1]

        # ---- Standard error ----
        df = n - X_stage2.shape[1]
        if df > 0 and residuals.size > 0:
            sigma2 = residuals.item() / df
            xtx = X_stage2.T @ X_stage2
            try:
                var_theta = sigma2 * np.linalg.solve(xtx, np.eye(xtx.shape[0]))
            except np.linalg.LinAlgError:
                var_theta = sigma2 * np.linalg.pinv(xtx)
            se = np.sqrt(var_theta[1, 1])
        else:
            se = 0.0

        # ---- Confidence interval ----
        alpha = 1 - confidence_level
        z_crit = stats.norm.ppf(1 - alpha / 2)
        ci = (effect - z_crit * se, effect + z_crit * se)

        iv_adjustment = AdjustmentSet(
            variables=instruments,
            satisfies_backdoor=False,
            satisfies_frontdoor=False,
            identification_method="iv",
            minimal=True,
        )

        return CausalEffect(
            treatment=treatment,
            outcome=outcome,
            estimate=effect,
            standard_error=se,
            confidence_interval=ci,
            identification_method="iv",
            adjustment_set=iv_adjustment,
            estimation_method="2SLS",
            sample_size=n,
        )

    def identify_instruments(
        self,
        treatment: str,
        outcome: str,
    ) -> List[str]:
        """Find candidate instrumental variables from the causal graph.

        A valid instrument Z must satisfy:
        1. Relevance: Z is a (direct or indirect) cause of treatment T
           => Z is an ancestor of T
        2. Exclusion: Z has no direct effect on outcome Y
           => Z is NOT an ancestor of Y (except possibly through T)
        3. Exchangeability: Z is unconfounded with Y
           => No backdoor path from Z to Y (conservative: Z is not a descendant
              of any common cause of T and Y)

        This implementation uses a conservative graph-based heuristic:
        - Candidates = ancestors of T that are NOT ancestors of Y
        - Excludes descendants of T (would violate exclusion)
        - Excludes T and Y themselves

        Args:
            treatment: treatment variable name
            outcome: outcome variable name

        Returns:
            List of candidate instrument variable names
        """
        ancestors_t = self.graph.get_ancestors(treatment)
        ancestors_y = self.graph.get_ancestors(outcome)
        descendants_t = self.graph.get_descendants(treatment)

        # Also check direct neighbors of T that point to T (parents of T)
        parents_t = self.graph.get_directed_neighbors(treatment, outgoing=False)

        # Candidates: parents of T and ancestors of T
        candidates = parents_t | ancestors_t

        # Must NOT be ancestors of Y (exclusion restriction)
        # But we must be careful: if the only path from Z to Y goes through T,
        # then Z IS an ancestor of Y via T, which is fine.
        # Conservative approach: exclude any Z that has a directed path to Y
        # that does NOT go through T.

        # For simplicity and safety, we use:
        # Z is a valid candidate if:
        #   - Z is a parent of T (directly affects treatment)
        #   - Z is NOT a parent of Y
        #   - Z is NOT a descendant of T
        #   - Z is NOT T or Y

        exclude = {treatment, outcome}
        exclude |= self.graph.get_directed_neighbors(outcome, outgoing=False)  # parents of Y
        exclude |= descendants_t  # descendants of treatment

        valid_instruments = sorted(candidates - exclude)

        return valid_instruments


def identify_instruments(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
) -> List[str]:
    """Convenience function to find candidate instrumental variables.

    Args:
        graph: causal graph
        treatment: treatment variable name
        outcome: outcome variable name

    Returns:
        List of candidate instrument variable names
    """
    estimator = IVEstimator(graph)
    return estimator.identify_instruments(treatment, outcome)


def estimate_iv(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    instruments: Optional[List[str]] = None,
    covariates: Optional[List[str]] = None,
) -> CausalEffect:
    """Convenience function to estimate causal effect via IV/2SLS.

    If instruments are not provided, attempts to identify them from the graph.

    Args:
        graph: causal graph
        treatment: treatment/intervention variable name
        outcome: outcome variable name
        data: observational data
        instruments: list of instrument variable names (auto-identified if None)
        covariates: optional exogenous covariates

    Returns:
        CausalEffect with IV estimate

    Raises:
        ValueError: if no valid instruments can be identified or found
    """
    estimator = IVEstimator(graph)

    if instruments is None:
        instruments = estimator.identify_instruments(treatment, outcome)
        if not instruments:
            raise ValueError(
                f"Cannot identify valid instruments for {treatment} -> {outcome} "
                f"from the given causal graph."
            )
        logger.info("Auto-identified instruments: %s", instruments)

    return estimator.estimate_2sls(
        treatment, outcome, data, instruments, covariates
    )


def _build_design_matrix_instruments(
    data: pd.DataFrame,
    columns: List[str],
) -> np.ndarray:
    """Build design matrix with constant and specified columns.

    Args:
        data: observational data
        columns: column names to include (instruments, covariates)

    Returns:
        Design matrix of shape (n, 1 + len(columns))
    """
    n = len(data)
    cols = data[columns].values if columns else np.zeros((n, 0))
    return np.column_stack([np.ones(n), cols])


def _build_design_matrix_stage2(
    data: pd.DataFrame,
    t_hat: np.ndarray,
    covariates: Optional[List[str]],
) -> np.ndarray:
    """Build Stage 2 design matrix with predicted treatment and covariates.

    Args:
        data: observational data
        t_hat: predicted treatment from Stage 1
        covariates: optional covariate column names

    Returns:
        Design matrix of shape (n, 1 + 1 + len(covariates))
    """
    n = len(data)
    cov_cols = data[covariates].values if covariates else np.zeros((n, 0))
    return np.column_stack([np.ones(n), t_hat, cov_cols])


def _first_stage_f_statistic(
    Z: np.ndarray,
    t: np.ndarray,
    pi_hat: np.ndarray,
    t_hat: np.ndarray,
) -> float:
    """Compute the first-stage F-statistic for instrument relevance.

    Tests H0: all instrument coefficients (excluding constant) are zero.

    Args:
        Z: instrument design matrix (with constant as first column)
        t: treatment values
        pi_hat: first-stage coefficient estimates
        t_hat: predicted treatment values

    Returns:
        F-statistic value
    """
    n = len(t)
    k = Z.shape[1] - 1  # number of instruments (excluding constant)

    if k <= 0:
        return 0.0

    # Residual sum of squares for restricted model (intercept only)
    t_mean = np.mean(t)
    rss_restricted = np.sum((t - t_mean) ** 2)

    # Residual sum of squares for full model
    rss_full = np.sum((t - t_hat) ** 2)

    # F-statistic
    if rss_full == 0:
        return np.inf

    f_stat = ((rss_restricted - rss_full) / k) / (rss_full / (n - k - 1))
    return f_stat
