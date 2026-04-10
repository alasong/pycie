"""Conditional independence test module

Implements statistical independence tests for causal discovery.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Optional, Tuple, Union
from dataclasses import dataclass
import warnings
from itertools import combinations as iter_combinations

from .types import IndependenceTestResult


def partial_correlation(
    data: pd.DataFrame,
    x: str,
    y: str,
    z: List[str]
) -> float:
    """Compute partial correlation coefficient

    Computes the partial correlation between X and Y given Z.

    Formula: rho(X,Y|Z) = (rho(X,Y) - rho(X,Z)rho(Y,Z)) / sqrt((1-rho^2(X,Z))(1-rho^2(Y,Z)))

    For multiple conditioning variables, uses the regression residual method.

    Args:
        data: DataFrame
        x: variable X
        y: variable Y
        z: list of conditioning variables

    Returns:
        Partial correlation coefficient in [-1, 1]
    """
    if len(z) == 0:
        # Unconditional correlation
        x_vals = data[x].values
        y_vals = data[y].values
        # Check for zero variance to avoid NaN from np.corrcoef
        if np.std(x_vals) == 0 or np.std(y_vals) == 0:
            return 0.0
        return np.corrcoef(x_vals, y_vals)[0, 1]

    # Compute regression residuals for X and Y on Z

    z_data = data[z].values

    # Regression residual of X on Z
    x_resid = _regression_residual(data[x].values, z_data)

    # Regression residual of Y on Z
    y_resid = _regression_residual(data[y].values, z_data)

    # Correlation of residuals is the partial correlation coefficient
    partial_corr = np.corrcoef(x_resid, y_resid)[0, 1]

    return partial_corr


def _regression_residual(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute linear regression residuals

    Args:
        y: dependent variable
        X: independent variable matrix

    Returns:
        Residual array
    """
    # Add constant term
    n = len(y)
    X_with_const = np.column_stack([np.ones(n), X])

    try:
        # Least squares estimation
        beta, residuals, rank, s = np.linalg.lstsq(X_with_const, y, rcond=None)
        # Compute residuals
        predicted = X_with_const @ beta
        resid = y - predicted
        return resid
    except Exception:
        # If regression fails, return original values
        return y


def fisher_z_test(
    partial_corr: float,
    n: int,
    k: int,
    alpha: float = 0.05
) -> Tuple[bool, float, float]:
    """Fisher Z test

    Tests whether partial correlation is significantly different from zero.

    Formula:
        Z = 0.5 * ln((1+r)/(1-r)) * sqrt(n-k-3)

    where r is partial correlation, n is sample size, k is number of conditioning variables.

    Args:
        partial_corr: partial correlation coefficient
        n: sample size
        k: number of conditioning variables
        alpha: significance level

    Returns:
        (is_independent, p_value, z_statistic)
    """
    if n - k - 3 <= 0:
        # Insufficient sample size
        return True, 1.0, 0.0

    # Fisher Z transformation
    # Avoid numerical issues when correlation coefficient is +/-1
    r = np.clip(partial_corr, -0.9999, 0.9999)
    z_value = 0.5 * np.log((1 + r) / (1 - r))

    # Standardize
    z_stat = z_value * np.sqrt(n - k - 3)

    # Two-tailed test p-value
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # Determine independence
    independent = p_value > alpha

    return independent, p_value, z_stat


def _rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
    """Compute RBF (Gaussian) kernel matrix between X and Y.

    K(x, y) = exp(-gamma * ||x - y||^2)

    Args:
        X: array of shape (n, d_x)
        Y: array of shape (m, d_y)
        gamma: kernel bandwidth parameter. If None, uses 1 / (n_features * var).

    Returns:
        Kernel matrix of shape (n, m)
    """
    if gamma is None:
        # Median heuristic: 1 / (n_features * median pairwise distance^2)
        # Use simplified heuristic: 1 / (n_features * variance)
        n_features = max(X.shape[1], 1)
        gamma = 1.0 / (n_features * np.var(X)) if np.var(X) > 0 else 1.0

    # Squared Euclidean distances: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * x.y
    X_sq = np.sum(X ** 2, axis=1, keepdims=True)  # (n, 1)
    Y_sq = np.sum(Y ** 2, axis=1, keepdims=True)  # (m, 1)
    dist_sq = X_sq + Y_sq.T - 2.0 * X @ Y.T  # (n, m)
    dist_sq = np.maximum(dist_sq, 0.0)  # Numerical stability

    return np.exp(-gamma * dist_sq)


def _center_kernel_matrix(K: np.ndarray) -> np.ndarray:
    """Center a kernel matrix in feature space.

    K_centered = (I - 1/n * 11^T) K (I - 1/n * 11^T)

    Args:
        K: kernel matrix of shape (n, n)

    Returns:
        Centered kernel matrix
    """
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def _hsic_statistic(
    x: np.ndarray,
    y: np.ndarray,
    kernel_x: str = "rbf",
    kernel_y: str = "rbf",
    gamma_x: Optional[float] = None,
    gamma_y: Optional[float] = None
) -> float:
    """Compute the HSIC statistic between x and y.

    HSIC = (1/(n-1)^2) * trace(K_centered @ L_centered)

    Args:
        x: array of shape (n,) or (n, d_x)
        y: array of shape (n,) or (n, d_y)
        kernel_x: kernel type for x ("rbf" or "linear")
        kernel_y: kernel type for y ("rbf" or "linear")
        gamma_x: RBF gamma for x
        gamma_y: RBF gamma for y

    Returns:
        HSIC statistic (non-negative)
    """
    x = np.asarray(x, dtype=float).reshape(-1, 1) if x.ndim == 1 else np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1) if y.ndim == 1 else np.asarray(y, dtype=float)

    n = x.shape[0]

    # Compute kernel matrices
    if kernel_x == "rbf":
        K = _rbf_kernel(x, x, gamma=gamma_x)
    else:  # linear
        K = x @ x.T

    if kernel_y == "rbf":
        L = _rbf_kernel(y, y, gamma=gamma_y)
    else:  # linear
        L = y @ y.T

    # Center kernel matrices
    K_c = _center_kernel_matrix(K)
    L_c = _center_kernel_matrix(L)

    # HSIC = trace(K_c @ L_c) / (n-1)^2
    hsic = np.sum(K_c * L_c) / ((n - 1) ** 2)

    return max(hsic, 0.0)


def hsic_test(
    x: np.ndarray,
    y: np.ndarray,
    kernel_x: str = "rbf",
    kernel_y: str = "rbf",
    gamma_x: Optional[float] = None,
    gamma_y: Optional[float] = None,
    n_permutations: int = 100,
    random_state: Optional[int] = None
) -> dict:
    """HSIC (Hilbert-Schmidt Independence Criterion) independence test.

    Uses permutation test to compute p-value for the null hypothesis
    that X and Y are independent.

    Args:
        x: array of shape (n,) or (n, d_x)
        y: array of shape (n,) or (n, d_y)
        kernel_x: kernel type for x ("rbf" or "linear")
        kernel_y: kernel type for y ("rbf" or "linear")
        gamma_x: RBF gamma for x (auto-computed if None)
        gamma_y: RBF gamma for y (auto-computed if None)
        n_permutations: number of permutations for p-value estimation
        random_state: random seed for reproducibility

    Returns:
        dict with keys: independent (bool), hsic_stat (float), p_value (float), method (str)
    """
    rng = np.random.RandomState(random_state)

    hsic_stat = _hsic_statistic(x, y, kernel_x, kernel_y, gamma_x, gamma_y)

    # Permutation test
    n = len(x)
    count = 0
    for _ in range(n_permutations):
        perm_idx = rng.permutation(n)
        perm_stat = _hsic_statistic(
            x, y[perm_idx], kernel_x, kernel_y, gamma_x, gamma_y
        )
        if perm_stat >= hsic_stat:
            count += 1

    p_value = (count + 1) / (n_permutations + 1)

    return {
        "independent": p_value > 0.05,
        "hsic_stat": float(hsic_stat),
        "p_value": float(p_value),
        "method": "hsic"
    }


def _distance_matrix(X: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distance matrix.

    Args:
        X: array of shape (n, d)

    Returns:
        Distance matrix of shape (n, n)
    """
    # ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 * x_i . x_j
    sq_norms = np.sum(X ** 2, axis=1)
    dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * X @ X.T
    dist_sq = np.maximum(dist_sq, 0.0)
    return np.sqrt(dist_sq)


def _double_center_distance_matrix(A: np.ndarray) -> np.ndarray:
    """Double-center a distance matrix.

    A_centered[i,j] = A[i,j] - A[i,:]_mean - A[:,j]_mean + A[:,:]_mean

    Args:
        A: distance matrix of shape (n, n)

    Returns:
        Double-centered distance matrix
    """
    n = A.shape[0]
    row_means = A.mean(axis=1, keepdims=True)
    col_means = A.mean(axis=0, keepdims=True)
    grand_mean = A.mean()
    return A - row_means - col_means + grand_mean


def _distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute distance correlation (dCor) between x and y.

    Args:
        x: array of shape (n,) or (n, d_x)
        y: array of shape (n,) or (n, d_y)

    Returns:
        Distance correlation in [0, 1]
    """
    x = np.asarray(x, dtype=float).reshape(-1, 1) if x.ndim == 1 else np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1) if y.ndim == 1 else np.asarray(y, dtype=float)

    n = x.shape[0]

    # Distance matrices
    A = _distance_matrix(x)
    B = _distance_matrix(y)

    # Double-centered distance matrices
    A_c = _double_center_distance_matrix(A)
    B_c = _double_center_distance_matrix(B)

    # Distance covariance and variances
    cov_sq = np.sum(A_c * B_c) / (n * n)
    var_a_sq = np.sum(A_c * A_c) / (n * n)
    var_b_sq = np.sum(B_c * B_c) / (n * n)

    denom = np.sqrt(var_a_sq * var_b_sq)
    if denom < 1e-12:
        return 0.0

    dcor_sq = cov_sq / denom
    return float(np.sqrt(max(dcor_sq, 0.0)))


def distance_correlation_test(
    x: np.ndarray,
    y: np.ndarray,
    n_permutations: int = 100,
    random_state: Optional[int] = None
) -> dict:
    """Distance correlation independence test.

    Uses permutation test to compute p-value for the null hypothesis
    that X and Y are independent.

    Args:
        x: array of shape (n,) or (n, d_x)
        y: array of shape (n,) or (n, d_y)
        n_permutations: number of permutations for p-value estimation
        random_state: random seed for reproducibility

    Returns:
        dict with keys: independent (bool), dcorr_stat (float), p_value (float), method (str)
    """
    rng = np.random.RandomState(random_state)

    dcorr_stat = _distance_correlation(x, y)

    # Permutation test
    n = len(x)
    count = 0
    for _ in range(n_permutations):
        perm_idx = rng.permutation(n)
        perm_stat = _distance_correlation(x, y[perm_idx])
        if perm_stat >= dcorr_stat:
            count += 1

    p_value = (count + 1) / (n_permutations + 1)

    return {
        "independent": p_value > 0.05,
        "dcorr_stat": float(dcorr_stat),
        "p_value": float(p_value),
        "method": "dcorr"
    }


def check_conditional_independence(
    data: pd.DataFrame,
    x: str,
    y: str,
    z: List[str],
    alpha: float = 0.05,
    method: str = "fisher_z",
    n_permutations: int = 100,
    random_state: Optional[int] = None
) -> IndependenceTestResult:
    """Conditional independence test

    Tests whether X and Y are independent given Z.

    Args:
        data: DataFrame
        x: variable X
        y: variable Y
        z: list of conditioning variables
        alpha: significance level
        method: test method - "fisher_z" (default), "hsic", or "dcorr"
        n_permutations: number of permutations for hsic/dcorr methods
        random_state: random seed for hsic/dcorr methods

    Returns:
        IndependenceTestResult containing test result
    """
    # Guard against empty data
    if len(data) == 0:
        return IndependenceTestResult(
            x=x,
            y=y,
            z=z,
            independent=True,
            p_value=1.0,
            test_statistic=0.0,
            test_method=method,
            partial_correlation=0.0
        )

    if method == "fisher_z":
        return _check_conditional_independence_fisher_z(
            data, x, y, z, alpha
        )
    elif method == "hsic":
        return _check_conditional_independence_hsic(
            data, x, y, z, alpha, n_permutations, random_state
        )
    elif method == "dcorr":
        return _check_conditional_independence_dcorr(
            data, x, y, z, alpha, n_permutations, random_state
        )
    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose from 'fisher_z', 'hsic', or 'dcorr'."
        )


def _check_conditional_independence_fisher_z(
    data: pd.DataFrame,
    x: str,
    y: str,
    z: List[str],
    alpha: float
) -> IndependenceTestResult:
    """Fisher Z test based on partial correlation."""
    n = len(data)
    k = len(z)

    # Compute partial correlation coefficient
    partial_corr = partial_correlation(data, x, y, z)

    # Fisher Z test
    independent, p_value, test_stat = fisher_z_test(partial_corr, n, k, alpha)

    return IndependenceTestResult(
        x=x,
        y=y,
        z=z,
        independent=independent,
        p_value=p_value,
        test_statistic=test_stat,
        test_method="partial_correlation_fisher_z",
        partial_correlation=partial_corr
    )


def _check_conditional_independence_hsic(
    data: pd.DataFrame,
    x: str,
    y: str,
    z: List[str],
    alpha: float,
    n_permutations: int,
    random_state: Optional[int]
) -> IndependenceTestResult:
    """HSIC-based conditional independence test.

    Uses regression-based approximation: regress X and Y on Z,
    then compute HSIC on the residuals.
    """
    x_vals = data[x].values.reshape(-1, 1)
    y_vals = data[y].values.reshape(-1, 1)

    if len(z) == 0:
        # Unconditional: direct HSIC
        result = hsic_test(
            x_vals, y_vals, n_permutations=n_permutations, random_state=random_state
        )
        return IndependenceTestResult(
            x=x,
            y=y,
            z=z,
            independent=result["independent"],
            p_value=result["p_value"],
            test_statistic=result["hsic_stat"],
            test_method="hsic",
            partial_correlation=None
        )

    # Regression-based approximation for conditional independence
    z_vals = data[z].values

    # Regress X on Z and get residuals
    x_resid = _regression_residual(x_vals.ravel(), z_vals).reshape(-1, 1)
    # Regress Y on Z and get residuals
    y_resid = _regression_residual(y_vals.ravel(), z_vals).reshape(-1, 1)

    # Compute HSIC on residuals
    result = hsic_test(
        x_resid, y_resid, n_permutations=n_permutations, random_state=random_state
    )
    return IndependenceTestResult(
        x=x,
        y=y,
        z=z,
        independent=result["independent"],
        p_value=result["p_value"],
        test_statistic=result["hsic_stat"],
        test_method="hsic",
        partial_correlation=None
    )


def _check_conditional_independence_dcorr(
    data: pd.DataFrame,
    x: str,
    y: str,
    z: List[str],
    alpha: float,
    n_permutations: int,
    random_state: Optional[int]
) -> IndependenceTestResult:
    """Distance correlation-based conditional independence test.

    Uses regression-based approximation: regress X and Y on Z,
    then compute distance correlation on the residuals.
    """
    x_vals = data[x].values.reshape(-1, 1)
    y_vals = data[y].values.reshape(-1, 1)

    if len(z) == 0:
        # Unconditional: direct dCor
        result = distance_correlation_test(
            x_vals, y_vals, n_permutations=n_permutations, random_state=random_state
        )
        return IndependenceTestResult(
            x=x,
            y=y,
            z=z,
            independent=result["independent"],
            p_value=result["p_value"],
            test_statistic=result["dcorr_stat"],
            test_method="dcorr",
            partial_correlation=None
        )

    # Regression-based approximation for conditional independence
    z_vals = data[z].values

    # Regress X on Z and get residuals
    x_resid = _regression_residual(x_vals.ravel(), z_vals).reshape(-1, 1)
    # Regress Y on Z and get residuals
    y_resid = _regression_residual(y_vals.ravel(), z_vals).reshape(-1, 1)

    # Compute distance correlation on residuals
    result = distance_correlation_test(
        x_resid, y_resid, n_permutations=n_permutations, random_state=random_state
    )
    return IndependenceTestResult(
        x=x,
        y=y,
        z=z,
        independent=result["independent"],
        p_value=result["p_value"],
        test_statistic=result["dcorr_stat"],
        test_method="dcorr",
        partial_correlation=None
    )


def mutual_information_test(
    data: pd.DataFrame,
    x: str,
    y: str,
    z: List[str],
    alpha: float = 0.05,
    n_bins: int = 10
) -> IndependenceTestResult:
    """Mutual information test (discretization method)

    Estimates conditional independence using mutual information.
    Suitable for mixed continuous and discrete variables.

    Args:
        data: DataFrame
        x: variable X
        y: variable Y
        z: list of conditioning variables
        alpha: significance level
        n_bins: number of discretization bins

    Returns:
        IndependenceTestResult
    """
    # Guard against empty data
    if len(data) == 0:
        warnings.warn("mutual_information_test received empty DataFrame; returning independent")
        return IndependenceTestResult(
            x=x,
            y=y,
            z=z,
            independent=True,
            p_value=1.0,
            test_statistic=0.0,
            test_method="mutual_information",
            mutual_information=0.0
        )

    # Discretize continuous variables
    data_discrete = data.copy()
    actual_bins = {}

    for col in [x, y] + z:
        if data[col].dtype in ['float64', 'int64']:
            # Equal-frequency discretization
            data_discrete[col] = pd.qcut(
                data[col],
                q=n_bins,
                labels=False,
                duplicates='drop'
            )
            # Track actual number of unique bins after qcut may drop duplicates
            actual_bins[col] = int(data_discrete[col].nunique())
        else:
            actual_bins[col] = int(data_discrete[col].nunique())

    # Compute conditional mutual information (data already discretized,
    # so _mutual_information should NOT re-bin)
    if len(z) == 0:
        mi = _mutual_information_discrete(
            data_discrete[x].values,
            data_discrete[y].values
        )
    else:
        mi = _conditional_mutual_information_discrete(
            data_discrete[x].values,
            data_discrete[y].values,
            data_discrete[z].values
        )

    # Use G-test for significance
    # Use actual number of bins (not n_bins) for correct degrees of freedom
    n = len(data)
    x_bins = actual_bins[x]
    y_bins = actual_bins[y]
    if len(z) == 0:
        df = (x_bins - 1) * (y_bins - 1)
    else:
        # Approximate: product of (z_i_bins - 1) for each conditioning variable
        z_df = 1
        for z_col in z:
            z_df *= max(actual_bins[z_col] - 1, 1)
        df = (x_bins - 1) * (y_bins - 1) * z_df

    # G statistic
    g_stat = 2 * n * mi

    # p-value
    p_value = 1 - stats.chi2.cdf(g_stat, df) if df > 0 else 1.0

    independent = p_value > alpha

    return IndependenceTestResult(
        x=x,
        y=y,
        z=z,
        independent=independent,
        p_value=p_value,
        test_statistic=g_stat,
        test_method="mutual_information",
        mutual_information=mi
    )


def _mutual_information_discrete(x: np.ndarray, y: np.ndarray) -> float:
    """Compute mutual information from already-discretized data.

    MI(X,Y) = sum P(x,y) log(P(x,y) / (P(x)P(y)))

    Note: x and y are assumed to be already discretized (integer bin labels).
    No re-binning is performed.
    """
    n = len(x)

    # Build joint distribution from discrete labels
    x_unique = np.unique(x)
    y_unique = np.unique(y)
    x_map = {v: i for i, v in enumerate(x_unique)}
    y_map = {v: i for i, v in enumerate(y_unique)}

    nx = len(x_unique)
    ny = len(y_unique)

    joint = np.zeros((nx, ny))
    for xi, yi in zip(x, y):
        joint[x_map[xi], y_map[yi]] += 1
    joint = joint / n

    # Marginal distribution
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)

    # Mutual information
    mi = 0.0
    for i in range(nx):
        for j in range(ny):
            if joint[i, j] > 0 and px[i] > 0 and py[j] > 0:
                mi += joint[i, j] * np.log(joint[i, j] / (px[i] * py[j]))

    return mi


def _conditional_mutual_information_discrete(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray
) -> float:
    """Compute conditional mutual information from already-discretized data.

    CMI(X,Y|Z) = sum P(z) * MI(X,Y | Z=z)

    Note: x, y, z are assumed to be already discretized. No re-binning is performed.
    """
    n = len(x)

    if z.ndim == 1:
        z = z.reshape(-1, 1)

    z_unique = np.unique(z, axis=0)

    cmi = 0.0
    for z_val in z_unique:
        if z.ndim == 1:
            mask = z == z_val[0]
        else:
            mask = (z == z_val).all(axis=1)

        if mask.sum() < 2:
            continue

        x_cond = x[mask]
        y_cond = y[mask]

        mi = _mutual_information_discrete(x_cond, y_cond)

        cmi += (mask.sum() / n) * mi

    return cmi


def batch_independence_tests(
    data: pd.DataFrame,
    pairs: List[Tuple[str, str]],
    alpha: float = 0.05,
    max_cond_size: int = 0,
    method: str = "fisher_z",
    n_permutations: int = 100,
    random_state: Optional[int] = None
) -> List[IndependenceTestResult]:
    """Batch independence test

    Performs independence tests on multiple pairs of variables.

    Args:
        data: DataFrame
        pairs: list of variable pairs [(X1, Y1), (X2, Y2), ...]
        alpha: significance level
        max_cond_size: maximum conditioning set size, 0 means unconditional
        method: test method - "fisher_z" (default), "hsic", or "dcorr"
        n_permutations: number of permutations for hsic/dcorr methods
        random_state: random seed for hsic/dcorr methods

    Returns:
        List of test results
    """
    results = []

    # All variables that could serve as conditioning variables
    all_vars = set(data.columns)

    for x, y in pairs:
        if max_cond_size == 0:
            # Unconditional independence test only
            result = check_conditional_independence(
                data, x, y, [], alpha, method=method,
                n_permutations=n_permutations, random_state=random_state
            )
            results.append(result)
        else:
            # Generate condition sets up to max_cond_size
            # Use variables other than x and y as candidates
            cond_candidates = sorted(all_vars - {x, y})
            condition_sets: List[List[str]] = []
            for size in range(0, min(max_cond_size, len(cond_candidates)) + 1):
                condition_sets.extend(
                    list(iter_combinations(cond_candidates, size))
                )

            for z in condition_sets:
                result = check_conditional_independence(
                    data, x, y, list(z), alpha, method=method,
                    n_permutations=n_permutations, random_state=random_state
                )
                results.append(result)

    return results