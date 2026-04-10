"""Meta-Learner based CATE (Conditional Average Treatment Effect) Estimation.

Implements three meta-learner approaches for heterogeneous treatment effect estimation:
- S-Learner: single model with treatment as a feature
- T-Learner: separate models for treated and control groups
- X-Learner: two-stage approach with imputed treatment effects

Each returns per-sample CATE estimates (np.ndarray of shape (n_samples,)).

Example:
    >>> cate_s = estimate_cate("S", treatment, confounders, outcome, data)
    >>> cate_t = estimate_cate("T", treatment, confounders, outcome, data)
    >>> cate_x = estimate_cate("X", treatment, confounders, outcome, data)
"""

import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Base learner selection
# ---------------------------------------------------------------------------

def _get_base_learner():
    """Return a sklearn RandomForestRegressor if available, else a simple OLS wrapper."""
    try:
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=100, random_state=42)
    except ImportError:
        return _OLSModel()


class _OLSModel:
    """Minimal OLS regressor used as fallback when sklearn is unavailable."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_OLSModel":
        n = X.shape[0]
        # Add intercept column
        X_with_const = np.column_stack([np.ones(n), X]) if X.ndim > 1 else np.column_stack([np.ones(n), X.reshape(-1, 1)])
        self._beta, _, _, _ = np.linalg.lstsq(X_with_const, y, rcond=None)
        self._p = X_with_const.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_with_const = np.column_stack([np.ones(X.shape[0]), X]) if X.ndim > 1 else np.column_stack([np.ones(X.shape[0]), X.reshape(-1, 1)])
        return X_with_const @ self._beta


# ---------------------------------------------------------------------------
# S-Learner
# ---------------------------------------------------------------------------

class SLearner:
    """S-Learner: single ML model with treatment as a feature.

    Fit a model mu(t, X) -> Y on [treatment, confounders].
    CATE(x) = mu(1, x) - mu(0, x).
    """

    def __init__(self, model=None):
        """
        Args:
            model: sklearn-compatible regressor with fit/predict. Defaults to RandomForest.
        """
        self.model = model if model is not None else _get_base_learner()

    def fit(self, treatment: np.ndarray, confounders: np.ndarray, outcome: np.ndarray) -> "SLearner":
        """
        Args:
            treatment: binary treatment array of shape (n,)
            confounders: feature matrix of shape (n, d)
            outcome: outcome array of shape (n,)
        """
        features = self._build_features(treatment, confounders)
        self.model.fit(features, outcome)
        return self

    def predict(self, confounders: np.ndarray) -> np.ndarray:
        """Return per-sample CATE estimates.

        CATE(x) = mu(t=1, x) - mu(t=0, x)
        """
        n = confounders.shape[0]
        features_t1 = self._build_features(np.ones(n), confounders)
        features_t0 = self._build_features(np.zeros(n), confounders)
        return self.model.predict(features_t1) - self.model.predict(features_t0)

    @staticmethod
    def _build_features(treatment: np.ndarray, confounders: np.ndarray) -> np.ndarray:
        treatment = treatment.reshape(-1, 1)
        if confounders.ndim == 1:
            confounders = confounders.reshape(-1, 1)
        return np.column_stack([treatment, confounders])


# ---------------------------------------------------------------------------
# T-Learner
# ---------------------------------------------------------------------------

class TLearner:
    """T-Learner: separate models for treated and control groups.

    Fit mu_1(X) on treated group, mu_0(X) on control group.
    CATE(x) = mu_1(x) - mu_0(x).
    """

    def __init__(self, model=None):
        """
        Args:
            model: sklearn-compatible regressor. A fresh copy is used for each group.
        """
        self._model_cls = model
        self.model_0 = None
        self.model_1 = None

    def fit(self, treatment: np.ndarray, confounders: np.ndarray, outcome: np.ndarray) -> "TLearner":
        treated_mask = treatment == 1
        control_mask = treatment == 0

        model_0 = self._make_model()
        model_1 = self._make_model()

        model_0.fit(confounders[control_mask], outcome[control_mask])
        model_1.fit(confounders[treated_mask], outcome[treated_mask])

        self.model_0 = model_0
        self.model_1 = model_1
        return self

    def predict(self, confounders: np.ndarray) -> np.ndarray:
        """Return per-sample CATE estimates."""
        return self.model_1.predict(confounders) - self.model_0.predict(confounders)

    def _make_model(self):
        if self._model_cls is not None:
            # Clone if possible (sklearn), else reuse
            try:
                from sklearn.base import clone
                return clone(self._model_cls)
            except (ImportError, TypeError):
                return self._model_cls
        return _get_base_learner()


# ---------------------------------------------------------------------------
# X-Learner
# ---------------------------------------------------------------------------

class XLearner:
    """X-Learner: two-stage approach with imputed treatment effects.

    Stage 1: Fit T-learner mu_0, mu_1.
    Stage 2: Impute individual treatment effects:
        D_1 = Y - mu_0(X) for treated
        D_0 = mu_1(X) - Y for control
        Fit tau_1(X) ~ D_1 on treated, tau_0(X) ~ D_0 on control.
    Predict: CATE(x) = e(x) * tau_0(x) + (1 - e(x)) * tau_1(x)
        where e(x) is the propensity score.
    """

    def __init__(self, model=None, propensity_model=None):
        """
        Args:
            model: base regressor for outcome and effect models.
            propensity_model: classifier for propensity score estimation.
                Defaults to logistic regression (or a simple heuristic fallback).
        """
        self._model_cls = model
        self._propensity_cls = propensity_model
        self.model_0 = None
        self.model_1 = None
        self.effect_model_0 = None
        self.effect_model_1 = None
        self.propensity_model = None

    def fit(self, treatment: np.ndarray, confounders: np.ndarray, outcome: np.ndarray) -> "XLearner":
        treated_mask = treatment == 1
        control_mask = treatment == 0

        # Stage 1: T-learner outcome models
        mu_0 = self._make_model()
        mu_1 = self._make_model()
        mu_0.fit(confounders[control_mask], outcome[control_mask])
        mu_1.fit(confounders[treated_mask], outcome[treated_mask])

        # Stage 2: Impute treatment effects
        # For treated: D_1 = Y - mu_0(X)
        imputed_1 = outcome[treated_mask] - mu_0.predict(confounders[treated_mask])
        # For control: D_0 = mu_1(X) - Y
        imputed_0 = mu_1.predict(confounders[control_mask]) - outcome[control_mask]

        # Train effect models on imputed effects
        tau_1 = self._make_model()
        tau_0 = self._make_model()
        tau_1.fit(confounders[treated_mask], imputed_1)
        tau_0.fit(confounders[control_mask], imputed_0)

        # Estimate propensity score
        prop_model = self._make_propensity_model()
        prop_model.fit(confounders, treatment)
        self.propensity_model = prop_model

        self.model_0 = mu_0
        self.model_1 = mu_1
        self.effect_model_0 = tau_0
        self.effect_model_1 = tau_1
        return self

    def predict(self, confounders: np.ndarray) -> np.ndarray:
        """Return per-sample CATE estimates.

        CATE(x) = e(x) * tau_0(x) + (1 - e(x)) * tau_1(x)
        """
        # Propensity score
        e_x = self.propensity_model.predict(confounders)
        e_x = np.clip(e_x, 0.01, 0.99)  # Avoid division by zero

        tau_0_pred = self.effect_model_0.predict(confounders)
        tau_1_pred = self.effect_model_1.predict(confounders)

        return e_x * tau_0_pred + (1 - e_x) * tau_1_pred

    def _make_model(self):
        if self._model_cls is not None:
            try:
                from sklearn.base import clone
                return clone(self._model_cls)
            except (ImportError, TypeError):
                return self._model_cls
        return _get_base_learner()

    def _make_propensity_model(self):
        if self._propensity_cls is not None:
            return self._propensity_cls
        # Try logistic regression, fall back to simple linear regression with rounding
        try:
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(max_iter=1000, random_state=42)
        except ImportError:
            return _PropensityFallback()


class _PropensityFallback:
    """Simple propensity score fallback when LogisticRegression is unavailable."""

    def fit(self, X: np.ndarray, y: np.ndarray):
        n = X.shape[0]
        X_c = np.column_stack([np.ones(n), X]) if X.ndim > 1 else np.column_stack([np.ones(n), X.reshape(-1, 1)])
        self._beta, _, _, _ = np.linalg.lstsq(X_c, y, rcond=None)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_c = np.column_stack([np.ones(X.shape[0]), X]) if X.ndim > 1 else np.column_stack([np.ones(X.shape[0]), X.reshape(-1, 1)])
        raw = X_c @ self._beta
        # Sigmoid to map to [0, 1]
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -20, 20)))


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def estimate_cate(
    method: str,
    treatment: np.ndarray,
    confounders: np.ndarray,
    outcome: np.ndarray,
    data=None,  # kept for API compatibility, not used
    model=None,
) -> np.ndarray:
    """Estimate CATE using the specified meta-learner.

    Args:
        method: one of "S", "T", "X" (case-insensitive)
        treatment: binary treatment array of shape (n,)
        confounders: feature matrix of shape (n, d) or DataFrame
        outcome: outcome array of shape (n,)
        data: deprecated, kept for API compatibility
        model: optional sklearn regressor to use as base learner

    Returns:
        CATE estimates for each sample, shape (n,)
    """
    # Accept DataFrame input for confounders
    if hasattr(confounders, "values"):
        confounders = confounders.values.astype(float)
    if hasattr(treatment, "values"):
        treatment = treatment.values
    if hasattr(outcome, "values"):
        outcome = outcome.values.astype(float)

    treatment = treatment.astype(float).ravel()
    outcome = outcome.astype(float).ravel()
    confounders = confounders.astype(float)
    if confounders.ndim == 1:
        confounders = confounders.reshape(-1, 1)

    method = method.upper().strip()

    if method == "S":
        learner = SLearner(model=model)
    elif method == "T":
        learner = TLearner(model=model)
    elif method == "X":
        learner = XLearner(model=model)
    else:
        raise ValueError(f"Unknown meta-learner method: {method!r}. Use 'S', 'T', or 'X'.")

    learner.fit(treatment, confounders, outcome)
    return learner.predict(confounders)
