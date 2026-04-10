"""Double/Debiased Machine Learning (DML) Estimator

Implements Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey, and Robins (2018):
"Double/debiased machine learning for treatment and structural parameters"

The DML approach uses cross-fitting to:
1. Learn nuisance functions (treatment model g and outcome model m) on K folds
2. Form residualized treatment and outcome
3. Regress residualized outcome on residualized treatment for the causal effect

This avoids the regularity bias that plagues naive ML-based causal estimation.
"""

import logging
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Optional, Set, Tuple, Any, TYPE_CHECKING

from .types import CausalGraph, CausalEffect, AdjustmentSet

logger = logging.getLogger(__name__)

# Optional sklearn import with graceful fallback
_SKLEARN_AVAILABLE = False
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold

    _SKLEARN_AVAILABLE = True
except ImportError:
    pass


class DoubleMLEstimator:
    """Double/Debiased ML estimator for causal effects.

    Implements the cross-fitting DML procedure from Chernozhukov et al. (2018).

    The estimator works in two stages:

    Stage 1 (nuisance estimation):
    - Split data into K folds
    - For each fold k, train nuisance models on the complement and predict on fold k:
      * Treatment model g(X): predict treatment T from confounders X
      * Outcome model m(X): predict outcome Y from confounders X
    - Compute residuals: V = T - g(X), U = Y - m(X)

    Stage 2 (effect estimation):
    - Regress U on V to get the treatment effect: U = theta * V + error
    - theta_hat = sum(V * U) / sum(V^2)

    Args:
        graph: Causal graph structure (used for adjustment set identification)
        nuisance_model: Nuisance model class (default: RandomForestRegressor if sklearn available)
        n_folds: Number of cross-fitting folds (default: 5)
        random_state: Random seed for reproducibility

    Example:
        >>> estimator = DoubleMLEstimator(graph)
        >>> effect = estimator.estimate_effect(
        ...     treatment="X", outcome="Y", data=df, adjustment_set={"Z1", "Z2"}
        ... )
        >>> print(effect)
    """

    def __init__(
        self,
        graph: CausalGraph,
        nuisance_model: Optional[Any] = None,
        n_folds: int = 5,
        random_state: Optional[int] = None,
    ):
        self.graph = graph
        self.n_folds = n_folds
        self.random_state = random_state

        if nuisance_model is not None:
            self.nuisance_model = nuisance_model
        elif _SKLEARN_AVAILABLE:
            self.nuisance_model = RandomForestRegressor(
                n_estimators=100, max_depth=5, random_state=random_state
            )
        else:
            self.nuisance_model = None  # Will fall back to OLS

    def estimate_effect(
        self,
        treatment: str,
        outcome: str,
        data: pd.DataFrame,
        adjustment_set: Optional[Set[str]] = None,
    ) -> CausalEffect:
        """Estimate causal effect using DML with cross-fitting.

        Args:
            treatment: Treatment variable name
            outcome: Outcome variable name
            data: Observational data
            adjustment_set: Set of confounders to adjust for. If None, auto-identified.

        Returns:
            CausalEffect with estimate, standard error, and confidence interval.

        Raises:
            ValueError: If adjustment set is empty or data is insufficient.
        """
        from .backdoor import BackdoorCriterion

        # Auto-identify adjustment set if not provided
        if adjustment_set is None:
            backdoor = BackdoorCriterion(self.graph)
            adj_result = backdoor.identify_adjustment_set(treatment, outcome)
            if adj_result is None:
                raise ValueError(
                    "Cannot identify a valid adjustment set for DML estimation. "
                    "Provide adjustment_set explicitly or ensure the graph satisfies "
                    "the backdoor criterion."
                )
            adjustment_set = set(adj_result.variables)

        if not adjustment_set:
            warnings.warn(
                "Empty adjustment set: DML reduces to simple difference in means. "
                "Consider providing confounders for valid causal identification."
            )

        # Run the DML procedure
        (
            estimate,
            standard_error,
            ci_lower,
            ci_upper,
            nuisance_info,
        ) = self._dml_procedure(treatment, outcome, data, adjustment_set)

        return CausalEffect(
            treatment=treatment,
            outcome=outcome,
            estimate=estimate,
            standard_error=standard_error,
            confidence_interval=(ci_lower, ci_upper),
            identification_method="backdoor",
            adjustment_set=AdjustmentSet(
                variables=list(adjustment_set),
                satisfies_backdoor=True,
                satisfies_frontdoor=False,
            ),
            estimation_method="DML",
            sample_size=len(data),
        )

    def _dml_procedure(
        self,
        treatment: str,
        outcome: str,
        data: pd.DataFrame,
        adjustment_set: Set[str],
    ) -> Tuple[float, float, float, float, Dict[str, Any]]:
        """Core DML estimation with cross-fitting.

        Returns:
            (estimate, standard_error, ci_lower, ci_upper, nuisance_info)
        """
        n = len(data)

        # Extract variables
        T = data[treatment].values.astype(float)
        Y = data[outcome].values.astype(float)

        confounder_cols = sorted(adjustment_set)
        X = data[confounder_cols].values.astype(float) if adjustment_set else np.zeros((n, 1))

        n_folds = min(self.n_folds, n)
        if n_folds < 2:
            raise ValueError(
                f"Need at least 2 samples for cross-fitting, got {n}"
            )

        # Create folds
        rng = np.random.default_rng(self.random_state)
        fold_indices = rng.permutation(n)
        fold_assignment = np.repeat(np.arange(n_folds), n // n_folds)
        # Distribute remainder
        remainder = n - len(fold_assignment)
        fold_assignment = np.concatenate([fold_assignment, np.arange(remainder)])
        fold_assignment = fold_assignment[:n]

        # Stage 1: Cross-fitted nuisance estimation
        T_residuals = np.zeros(n)
        Y_residuals = np.zeros(n)

        for k in range(n_folds):
            test_mask = fold_assignment == k
            train_mask = ~test_mask

            X_train, X_test = X[train_mask], X[test_mask]
            T_train, T_test = T[train_mask], T[test_mask]
            Y_train, Y_test = Y[train_mask], Y[test_mask]

            # Predict treatment from confounders (nuisance model g)
            g_hat_test = self._fit_predict(X_train, T_train, X_test)

            # Predict outcome from confounders (nuisance model m)
            m_hat_test = self._fit_predict(X_train, Y_train, X_test)

            T_residuals[test_mask] = T_test - g_hat_test
            Y_residuals[test_mask] = Y_test - m_hat_test

        # Stage 2: Regress residualized outcome on residualized treatment
        # theta_hat = sum(V * U) / sum(V^2)  (partialling out)
        numerator = np.sum(T_residuals * Y_residuals)
        denominator = np.sum(T_residuals ** 2)

        if denominator == 0:
            raise ValueError(
                "Zero residual variance in treatment. The nuisance model perfectly "
                "predicts treatment from confounders. Try a simpler nuisance model "
                "or check for multicollinearity."
            )

        estimate = numerator / denominator

        # Standard error via the efficient influence function
        # sigma^2_hat = (1/n) * sum( (V_i * U_i - theta_hat * V_i^2)^2 ) / ( (1/n)*sum(V_i^2) )^2
        psi = T_residuals * (Y_residuals - estimate * T_residuals)
        J_hat = np.mean(T_residuals ** 2)
        sigma_hat = np.mean(psi ** 2)

        if J_hat > 0:
            asymptotic_var = sigma_hat / (n * J_hat ** 2)
            standard_error = np.sqrt(asymptotic_var)
        else:
            standard_error = 0.0
            warnings.warn(
                "Degenerate Jacobian: standard error may be unreliable."
            )

        # 95% confidence interval
        z = stats.norm.ppf(0.975)
        ci_lower = estimate - z * standard_error
        ci_upper = estimate + z * standard_error

        nuisance_info = {
            "n_folds": n_folds,
            "sklearn_used": _SKLEARN_AVAILABLE,
            "treatment_residual_mean": float(np.mean(T_residuals)),
            "treatment_residual_std": float(np.std(T_residuals)),
        }

        return estimate, standard_error, ci_lower, ci_upper, nuisance_info

    def _fit_predict(
        self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
    ) -> np.ndarray:
        """Fit a nuisance model on training data and predict on test data.

        Falls back to OLS if sklearn is not available.
        """
        if self.nuisance_model is not None and _SKLEARN_AVAILABLE:
            # Clone the model to avoid state leakage across folds
            model = self._clone_model()
            model.fit(X_train, y_train)
            return model.predict(X_test)
        else:
            # Fallback: OLS with constant
            return self._ols_fit_predict(X_train, y_train, X_test)

    def _clone_model(self) -> Any:
        """Create a fresh copy of the nuisance model."""
        if hasattr(self.nuisance_model, "get_params"):
            return type(self.nuisance_model)(**self.nuisance_model.get_params())
        # Manual clone for sklearn models without get_params
        return type(self.nuisance_model)(
            n_estimators=100,
            max_depth=5,
            random_state=self.random_state,
        )

    @staticmethod
    def _ols_fit_predict(
        X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
    ) -> np.ndarray:
        """Ordinary least squares fit and predict (sklearn-free fallback).

        Adds a constant term and solves via normal equations.
        """
        n_train = X_train.shape[0]
        X_train_aug = np.column_stack([np.ones(n_train), X_train])
        n_test = X_test.shape[0]
        X_test_aug = np.column_stack([np.ones(n_test), X_test])

        beta, _, _, _ = np.linalg.lstsq(X_train_aug, y_train, rcond=None)
        return X_test_aug @ beta


def estimate_dml(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    adjustment_set: Optional[Set[str]] = None,
    n_folds: int = 5,
    random_state: Optional[int] = None,
) -> CausalEffect:
    """Convenience function for DML estimation.

    Args:
        graph: Causal graph structure
        treatment: Treatment variable name
        outcome: Outcome variable name
        data: Observational data
        adjustment_set: Confounders to adjust for. Auto-identified if None.
        n_folds: Number of cross-fitting folds (default: 5)
        random_state: Random seed for reproducibility

    Returns:
        CausalEffect with DML estimate, standard error, and confidence interval.

    Example:
        >>> effect = estimate_dml(
        ...     graph, treatment="X", outcome="Y", data=df, adjustment_set={"Z"}
        ... )
        >>> print(f"Effect: {effect.estimate:.3f}")
    """
    estimator = DoubleMLEstimator(
        graph=graph, n_folds=n_folds, random_state=random_state
    )
    return estimator.estimate_effect(
        treatment=treatment,
        outcome=outcome,
        data=data,
        adjustment_set=adjustment_set,
    )
