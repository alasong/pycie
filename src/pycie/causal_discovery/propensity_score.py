"""Propensity Score Methods

Implements propensity score estimation and causal effect estimation
via weighting and matching, following the DoWhy approach.

Supported methods:
- IPTW: Inverse Probability of Treatment Weighting
- Matching: Nearest-neighbor matching on propensity scores

Example:
    >>> ps = estimate_propensity_score("treatment", ["confounder1", "confounder2"], data)
    >>> ate = estimate_ate_weighted("treatment", "outcome", ps, data, method="IPTW")
    >>> ate_matched = estimate_ate_matched("treatment", "outcome", ps, data)
"""

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from .types import CausalEffect, AdjustmentSet

logger = logging.getLogger(__name__)

# Clip propensity scores to avoid division by zero
PS_CLIP_EPS = 1e-5


def estimate_propensity_score(
    treatment: str,
    confounders: List[str],
    data: pd.DataFrame,
    model: Optional[LogisticRegression] = None,
) -> np.ndarray:
    """Estimate propensity scores P(T=1|X) via logistic regression.

    Args:
        treatment: binary treatment column name.
        confounders: list of confounder column names used as features.
        data: observational data.
        model: optional pre-configured LogisticRegression. A default model
            with lbfgs solver and max_iter=1000 is used if None.

    Returns:
        Propensity scores of shape (n_samples,), clipped to [eps, 1-eps].
    """
    X = data[confounders].values
    y = data[treatment].values

    if model is None:
        model = LogisticRegression(solver="lbfgs", max_iter=1000)

    model.fit(X, y)
    ps = model.predict_proba(X)[:, 1]

    # Clip to avoid extreme weights
    ps = np.clip(ps, PS_CLIP_EPS, 1 - PS_CLIP_EPS)
    return ps


def estimate_ate_weighted(
    treatment: str,
    outcome: str,
    propensity_scores: np.ndarray,
    data: pd.DataFrame,
    method: str = "IPTW",
) -> CausalEffect:
    """Estimate ATE using inverse probability weighting.

    Args:
        treatment: treatment column name (binary 0/1).
        outcome: outcome column name (continuous).
        propensity_scores: P(T=1|X) for each sample.
        data: observational data.
        method: weighting method. Currently only "IPTW" is supported.

    Returns:
        CausalEffect with weighted ATE estimate and standard error.

    Raises:
        ValueError: if an unsupported weighting method is specified.
    """
    if method != "IPTW":
        raise ValueError(f"Unknown weighting method: {method}. Use 'IPTW'.")

    T = data[treatment].values.astype(float)
    Y = data[outcome].values.astype(float)
    ps = propensity_scores

    # Stabilized IPTW weights
    # For treated:   p_T / PS
    # For control:   (1 - p_T) / (1 - PS)
    p_T = np.mean(T)
    weights = np.where(T == 1, p_T / ps, (1 - p_T) / (1 - ps))

    n = len(Y)

    # Weighted outcome means for each treatment group
    treated_mask = T == 1
    control_mask = ~treated_mask

    w_treated = weights[treated_mask]
    w_control = weights[control_mask]
    Y_treated = Y[treated_mask]
    Y_control = Y[control_mask]

    # Normalized weights
    w_treated_sum = np.sum(w_treated)
    w_control_sum = np.sum(w_control)

    if w_treated_sum == 0 or w_control_sum == 0:
        raise ValueError(
            "IPTW weights are degenerate. Check propensity score quality."
        )

    mean_treated = np.sum(w_treated * Y_treated) / w_treated_sum
    mean_control = np.sum(w_control * Y_control) / w_control_sum

    ate = mean_treated - mean_control

    # Standard error via linearization (robust sandwich estimator)
    # Using the influence function approach
    influence_treated = w_treated * (Y_treated - mean_treated) / w_treated_sum
    influence_control = w_control * (Y_control - mean_control) / w_control_sum

    var_treated = np.sum(influence_treated ** 2)
    var_control = np.sum(influence_control ** 2)

    se = np.sqrt(var_treated + var_control)

    # 95% confidence interval
    z = stats.norm.ppf(0.975)
    ci = (ate - z * se, ate + z * se)

    return CausalEffect(
        treatment=treatment,
        outcome=outcome,
        estimate=ate,
        standard_error=se,
        confidence_interval=ci,
        identification_method="propensity_score_weighting",
        adjustment_set=AdjustmentSet(
            variables=[],
            satisfies_backdoor=True,
            satisfies_frontdoor=False,
        ),
        estimation_method=f"IPTW ({method})",
        sample_size=n,
    )


def estimate_ate_matched(
    treatment: str,
    outcome: str,
    propensity_scores: np.ndarray,
    data: pd.DataFrame,
    n_neighbors: int = 1,
    caliper: Optional[float] = None,
    replace: bool = False,
) -> CausalEffect:
    """Estimate ATE using nearest-neighbor matching on propensity scores.

    Each treated unit is matched to the nearest control unit(s) on the
    propensity score. The ATE is the average of matched differences.

    Args:
        treatment: treatment column name (binary 0/1).
        outcome: outcome column name (continuous).
        propensity_scores: P(T=1|X) for each sample.
        data: observational data.
        n_neighbors: number of control matches per treated unit.
        caliper: maximum allowed propensity score distance for a match.
            Units that cannot be matched within the caliper are dropped.
        replace: whether control units can be matched to multiple treated units.

    Returns:
        CausalEffect with matched ATE estimate and standard error.
    """
    T = data[treatment].values.astype(float)
    Y = data[outcome].values.astype(float)
    ps = propensity_scores.reshape(-1, 1)

    treated_idx = np.where(T == 1)[0]
    control_idx = np.where(T == 0)[0]

    if len(treated_idx) == 0 or len(control_idx) == 0:
        raise ValueError(
            "Both treatment and control groups must have at least one sample."
        )

    ps_control = ps[control_idx]
    ps_treated = ps[treated_idx]

    # Fit nearest neighbors on control units
    nn = NearestNeighbors(n_neighbors=min(n_neighbors, len(control_idx)), metric="euclidean")
    nn.fit(ps_control)
    distances, indices = nn.kneighbors(ps_treated)

    # Apply caliper if specified
    if caliper is not None:
        within_caliper = distances <= caliper
        # Filter out treated units with no matches within caliper
        valid = within_caliper.any(axis=1)
        if not valid.any():
            raise ValueError(
                f"No matches found within caliper={caliper}. "
                "Consider increasing the caliper width."
            )
        treated_idx = treated_idx[valid]
        distances = distances[valid]
        indices = indices[valid]
        within_caliper = within_caliper[valid]

    Y_treated = Y[treated_idx]

    # Average matched control outcome per treated unit
    matched_control_outcomes = []
    for i, idx_arr in enumerate(indices):
        if caliper is not None:
            valid_matches = idx_arr[within_caliper[i]]
            if len(valid_matches) == 0:
                matched_control_outcomes.append(np.nan)
                continue
        else:
            valid_matches = idx_arr

        matched_ys = Y[control_idx[valid_matches]]
        matched_control_outcomes.append(np.mean(matched_ys))

    matched_control_outcomes = np.array(matched_control_outcomes, dtype=float)

    # Drop unmatched units (NaN)
    valid_mask = ~np.isnan(matched_control_outcomes)
    individual_effects = Y_treated[valid_mask] - matched_control_outcomes[valid_mask]

    if len(individual_effects) == 0:
        raise ValueError("No valid matches after caliper filtering.")

    ate = np.mean(individual_effects)

    # Standard error of the mean difference
    se = np.std(individual_effects, ddof=1) / np.sqrt(len(individual_effects)) if len(individual_effects) > 1 else 0.0

    # 95% confidence interval
    z = stats.norm.ppf(0.975)
    ci = (ate - z * se, ate + z * se)

    n_matched = int(np.sum(valid_mask))

    return CausalEffect(
        treatment=treatment,
        outcome=outcome,
        estimate=ate,
        standard_error=se,
        confidence_interval=ci,
        identification_method="propensity_score_matching",
        adjustment_set=AdjustmentSet(
            variables=[],
            satisfies_backdoor=True,
            satisfies_frontdoor=False,
        ),
        estimation_method=f"Matching (k={n_neighbors})",
        sample_size=n_matched,
    )


def assess_balance(
    treatment: str,
    confounders: List[str],
    propensity_scores: np.ndarray,
    data: pd.DataFrame,
    standardized_diff_threshold: float = 0.1,
) -> Dict[str, Any]:
    """Assess covariate balance before and after propensity score weighting.

    Computes standardized mean differences (SMD) for each confounder between
    treated and control groups, both unweighted and IPTW-weighted.

    Args:
        treatment: binary treatment column name (0/1).
        confounders: list of confounder column names.
        propensity_scores: P(T=1|X) for each sample.
        data: observational data.
        standardized_diff_threshold: threshold for flagging imbalance.
            Variables with |SMD| > threshold are flagged.

    Returns:
        Dict with per-variable balance statistics:
            - "balance": dict mapping variable name to dict with keys
              "smd_unweighted", "smd_weighted", "balanced" (bool).
            - "max_smd_unweighted": maximum absolute SMD before weighting.
            - "max_smd_weighted": maximum absolute SMD after weighting.
            - "n_imbalanced_pre": count of variables exceeding threshold pre-weight.
            - "n_imbalanced_post": count of variables exceeding threshold post-weight.
            - "threshold": the threshold used.
    """
    T = data[treatment].values.astype(float)
    ps = propensity_scores

    # Compute IPTW weights
    p_T = np.mean(T)
    weights = np.where(T == 1, p_T / ps, (1 - p_T) / (1 - ps))

    treated_mask = T == 1
    control_mask = ~treated_mask

    balance: Dict[str, Any] = {}
    smd_unweighted_list: List[float] = []
    smd_weighted_list: List[float] = []
    n_imbalanced_pre = 0
    n_imbalanced_post = 0

    for var in confounders:
        X = data[var].values.astype(float)

        # Unweighted means and pooled SD
        mean_t_unw = np.mean(X[treated_mask])
        mean_c_unw = np.mean(X[control_mask])
        var_t_unw = np.var(X[treated_mask], ddof=1)
        var_c_unw = np.var(X[control_mask], ddof=1)
        pooled_sd_unw = np.sqrt((var_t_unw + var_c_unw) / 2)

        smd_unweighted = (
            (mean_t_unw - mean_c_unw) / pooled_sd_unw
            if pooled_sd_unw > 0
            else 0.0
        )

        # Weighted means and pooled SD
        w_t = weights[treated_mask]
        w_c = weights[control_mask]
        X_t = X[treated_mask]
        X_c = X[control_mask]

        mean_t_w = np.sum(w_t * X_t) / np.sum(w_t)
        mean_c_w = np.sum(w_c * X_c) / np.sum(w_c)

        # Weighted variance
        var_t_w = np.sum(w_t * (X_t - mean_t_w) ** 2) / np.sum(w_t)
        var_c_w = np.sum(w_c * (X_c - mean_c_w) ** 2) / np.sum(w_c)
        pooled_sd_w = np.sqrt((var_t_w + var_c_w) / 2)

        smd_weighted = (
            (mean_t_w - mean_c_w) / pooled_sd_w if pooled_sd_w > 0 else 0.0
        )

        abs_smd_unw = abs(smd_unweighted)
        abs_smd_w = abs(smd_weighted)

        balance[var] = {
            "smd_unweighted": smd_unweighted,
            "smd_weighted": smd_weighted,
            "balanced": bool(abs_smd_w < standardized_diff_threshold),
        }

        smd_unweighted_list.append(abs_smd_unw)
        smd_weighted_list.append(abs_smd_w)

        if abs_smd_unw > standardized_diff_threshold:
            n_imbalanced_pre += 1
        if abs_smd_w > standardized_diff_threshold:
            n_imbalanced_post += 1

    return {
        "balance": balance,
        "max_smd_unweighted": max(smd_unweighted_list) if smd_unweighted_list else 0.0,
        "max_smd_weighted": max(smd_weighted_list) if smd_weighted_list else 0.0,
        "n_imbalanced_pre": n_imbalanced_pre,
        "n_imbalanced_post": n_imbalanced_post,
        "threshold": standardized_diff_threshold,
    }


def assess_overlap(
    propensity_scores: np.ndarray,
    treatment: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Assess the overlap / common support assumption.

    Divides the propensity score range into bins and checks whether each bin
    contains both treated and control units. Bins with only treated or only
    control units violate the overlap assumption.

    Args:
        propensity_scores: P(T=1|X) for each sample.
        treatment: binary treatment array (0/1).
        n_bins: number of propensity score bins.

    Returns:
        Dict with overlap diagnostics:
            - "bins": list of dicts, each with keys
              "bin_low", "bin_high", "n_treated", "n_control",
              "prop_treated", "common_support" (bool).
            - "n_violations": number of bins lacking common support.
            - "prop_in_common_support": proportion of all units in bins
              with common support.
            - "warnings": list of warning messages for violated bins.
    """
    ps = propensity_scores
    T = treatment.astype(int)

    bin_edges = np.linspace(np.min(ps), np.max(ps), n_bins + 1)
    bins_info: List[Dict[str, Any]] = []
    warnings_list: List[str] = []
    n_violations = 0
    n_in_common_support = 0

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        # Include right edge on last bin
        if i == n_bins - 1:
            mask = (ps >= lo) & (ps <= hi)
        else:
            mask = (ps >= lo) & (ps < hi)

        n_treated = int(np.sum(T[mask] == 1))
        n_control = int(np.sum(T[mask] == 0))
        n_total = n_treated + n_control

        prop_treated = n_treated / n_total if n_total > 0 else 0.0
        common_support = n_treated > 0 and n_control > 0

        if not common_support and n_total > 0:
            n_violations += 1
            warnings_list.append(
                f"Bin [{lo:.3f}, {hi:.3f}]: "
                f"only {'treated' if n_treated > 0 else 'control'} "
                f"units (n={n_total})"
            )
        else:
            n_in_common_support += n_total

        bins_info.append({
            "bin_low": lo,
            "bin_high": hi,
            "n_treated": n_treated,
            "n_control": n_control,
            "prop_treated": prop_treated,
            "common_support": common_support,
        })

    prop_in_common = n_in_common_support / len(ps) if len(ps) > 0 else 0.0

    if n_violations > 0:
        for w in warnings_list:
            warnings.warn(w)

    return {
        "bins": bins_info,
        "n_violations": n_violations,
        "prop_in_common_support": prop_in_common,
        "warnings": warnings_list,
    }


def plot_love_plot(
    treatment: str,
    propensity_scores: np.ndarray,
    confounders: List[str],
    data: pd.DataFrame,
) -> Dict[str, Any]:
    """Return Love plot data structure for covariate balance visualization.

    A Love plot shows standardized mean differences before and after weighting
    as horizontal lines, making it easy to spot imbalanced covariates.

    Args:
        treatment: binary treatment column name (0/1).
        propensity_scores: P(T=1|X) for each sample.
        confounders: list of confounder column names.
        data: observational data.

    Returns:
        Dict suitable for downstream visualization (e.g., matplotlib barh):
            - "variables": list of confounder names.
            - "smd_unweighted": list of unweighted SMD values.
            - "smd_weighted": list of weighted SMD values.
            - "threshold": the default 0.1 threshold (for reference lines).
            - "n_variables": number of variables.
    """
    balance_result = assess_balance(
        treatment, confounders, propensity_scores, data
    )

    variables = confounders
    smd_unweighted = [balance_result["balance"][v]["smd_unweighted"] for v in variables]
    smd_weighted = [balance_result["balance"][v]["smd_weighted"] for v in variables]

    return {
        "variables": variables,
        "smd_unweighted": smd_unweighted,
        "smd_weighted": smd_weighted,
        "threshold": 0.1,
        "n_variables": len(variables),
    }


# ---------------------------------------------------------------------------
# Module-level convenience functions matching existing API patterns
# ---------------------------------------------------------------------------


def propensity_score_weighting(
    treatment: str,
    outcome: str,
    confounders: List[str],
    data: pd.DataFrame,
    method: str = "IPTW",
) -> CausalEffect:
    """Convenience function: estimate propensity scores then compute weighted ATE.

    Args:
        treatment: treatment column name.
        outcome: outcome column name.
        confounders: list of confounder column names.
        data: observational data.
        method: weighting method (default "IPTW").

    Returns:
        CausalEffect with IPTW ATE estimate.
    """
    ps = estimate_propensity_score(treatment, confounders, data)
    return estimate_ate_weighted(treatment, outcome, ps, data, method=method)


def propensity_score_matching(
    treatment: str,
    outcome: str,
    confounders: List[str],
    data: pd.DataFrame,
    n_neighbors: int = 1,
    caliper: Optional[float] = None,
) -> CausalEffect:
    """Convenience function: estimate propensity scores then compute matched ATE.

    Args:
        treatment: treatment column name.
        outcome: outcome column name.
        confounders: list of confounder column names.
        data: observational data.
        n_neighbors: number of control matches per treated unit.
        caliper: maximum allowed propensity score distance for a match.

    Returns:
        CausalEffect with matched ATE estimate.
    """
    ps = estimate_propensity_score(treatment, confounders, data)
    return estimate_ate_matched(
        treatment, outcome, ps, data, n_neighbors=n_neighbors, caliper=caliper
    )
