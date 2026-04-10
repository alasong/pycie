"""Meta-Learner CATE Estimation unit tests.

Tests for SLearner, TLearner, XLearner, and estimate_cate convenience function.
"""

import pytest
import numpy as np
import pandas as pd

from pycie.causal_discovery.meta_learners import (
    SLearner,
    TLearner,
    XLearner,
    estimate_cate,
    _get_base_learner,
)


def _make_cate_data(true_effect_fn=None, n=1000, rng=None):
    """Generate confounded data with heterogeneous treatment effect.

    Z -> T -> Y
    Z -> Y
    Treatment effect varies with Z: tau(Z) = true_effect_fn(Z)

    By default, tau(Z) = 0.5 + 0.3 * Z (heterogeneous).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    if true_effect_fn is None:
        true_effect_fn = lambda z: 0.5 + 0.3 * z

    Z = rng.standard_normal(n)
    # Binary treatment with propensity depending on Z
    propensity = 1.0 / (1.0 + np.exp(-(0.5 * Z)))
    T = (rng.random(n) < propensity).astype(float)
    # Outcome with heterogeneous treatment effect
    tau = true_effect_fn(Z)
    Y = tau * T + 0.4 * Z + 0.3 * rng.standard_normal(n)

    confounders = Z.reshape(-1, 1)
    return T, confounders, Y, Z


def _make_cate_data_multi_conf(n=1000, rng=None):
    """Generate data with multiple confounders."""
    if rng is None:
        rng = np.random.default_rng(42)

    Z1 = rng.standard_normal(n)
    Z2 = rng.standard_normal(n)
    Z3 = rng.standard_normal(n)

    # Binary treatment
    logit = 0.3 * Z1 + 0.2 * Z2 - 0.1 * Z3
    propensity = 1.0 / (1.0 + np.exp(-logit))
    T = (rng.random(n) < propensity).astype(float)

    # Constant treatment effect = 0.8
    Y = 0.8 * T + 0.5 * Z1 + 0.3 * Z2 + 0.2 * Z3 + 0.3 * rng.standard_normal(n)

    confounders = np.column_stack([Z1, Z2, Z3])
    return T, confounders, Y


class TestSLearner:
    """Tests for S-Learner."""

    def test_basic_cate(self):
        """S-Learner should return CATE estimates of correct shape."""
        T, X, Y, Z = _make_cate_data()
        learner = SLearner()
        learner.fit(T, X, Y)
        cate = learner.predict(X)
        assert cate.shape == (len(Y),)

    def test_cate_sign(self):
        """Average CATE should be positive for positive treatment effect."""
        T, X, Y, Z = _make_cate_data()
        learner = SLearner()
        learner.fit(T, X, Y)
        cate = learner.predict(X)
        assert np.mean(cate) > 0

    def test_fit_returns_self(self):
        result = SLearner().fit(*_make_cate_data()[:3])
        assert isinstance(result, SLearner)


class TestTLearner:
    """Tests for T-Learner."""

    def test_basic_cate(self):
        T, X, Y, Z = _make_cate_data()
        learner = TLearner()
        learner.fit(T, X, Y)
        cate = learner.predict(X)
        assert cate.shape == (len(Y),)

    def test_cate_sign(self):
        T, X, Y, Z = _make_cate_data()
        learner = TLearner()
        learner.fit(T, X, Y)
        cate = learner.predict(X)
        assert np.mean(cate) > 0

    def test_fit_returns_self(self):
        result = TLearner().fit(*_make_cate_data()[:3])
        assert isinstance(result, TLearner)


class TestXLearner:
    """Tests for X-Learner."""

    def test_basic_cate(self):
        T, X, Y, Z = _make_cate_data()
        learner = XLearner()
        learner.fit(T, X, Y)
        cate = learner.predict(X)
        assert cate.shape == (len(Y),)

    def test_cate_sign(self):
        T, X, Y, Z = _make_cate_data()
        learner = XLearner()
        learner.fit(T, X, Y)
        cate = learner.predict(X)
        assert np.mean(cate) > 0

    def test_fit_returns_self(self):
        result = XLearner().fit(*_make_cate_data()[:3])
        assert isinstance(result, XLearner)


class TestAllLearnersMultiConfounders:
    """Test all learners with multiple confounders."""

    @pytest.mark.parametrize("Learner", [SLearner, TLearner, XLearner])
    def test_multi_confounders(self, Learner):
        T, X, Y = _make_cate_data_multi_conf()
        learner = Learner()
        learner.fit(T, X, Y)
        cate = learner.predict(X)
        assert cate.shape == (len(Y),)
        # Average CATE should be close to true effect 0.8
        assert abs(np.mean(cate) - 0.8) < 0.5


class TestEstimateCATE:
    """Tests for estimate_cate convenience function."""

    def test_method_s(self):
        T, X, Y, Z = _make_cate_data()
        cate = estimate_cate("S", T, X, Y)
        assert cate.shape == (len(Y),)

    def test_method_t(self):
        T, X, Y, Z = _make_cate_data()
        cate = estimate_cate("T", T, X, Y)
        assert cate.shape == (len(Y),)

    def test_method_x(self):
        T, X, Y, Z = _make_cate_data()
        cate = estimate_cate("X", T, X, Y)
        assert cate.shape == (len(Y),)

    def test_case_insensitive(self):
        T, X, Y, _ = _make_cate_data()
        cate_s = estimate_cate("s", T, X, Y)
        cate_S = estimate_cate("S", T, X, Y)
        np.testing.assert_array_equal(cate_s, cate_S)

    def test_invalid_method(self):
        T, X, Y, _ = _make_cate_data()
        with pytest.raises(ValueError, match="Unknown meta-learner method"):
            estimate_cate("Z", T, X, Y)

    def test_with_dataframe(self):
        """Should accept DataFrame confounders."""
        T, X, Y, Z = _make_cate_data()
        df = pd.DataFrame({"Z": Z.ravel()})
        cate = estimate_cate("T", T, df, Y)
        assert cate.shape == (len(Y),)

    def test_with_series_treatment(self):
        """Should accept Series treatment."""
        _, X, Y, Z = _make_cate_data()
        T = pd.Series(np.random.default_rng(42).choice([0, 1], size=len(Y)))
        cate = estimate_cate("S", T, X, Y)
        assert cate.shape == (len(Y),)

    def test_deterministic_results(self):
        """Same input should produce same output."""
        T, X, Y, _ = _make_cate_data()
        cate1 = estimate_cate("T", T, X, Y)
        cate2 = estimate_cate("T", T, X, Y)
        np.testing.assert_array_equal(cate1, cate2)

    def test_single_confounder_1d(self):
        """Should handle 1D confounder array."""
        T, X, Y, Z = _make_cate_data()
        cate = estimate_cate("S", T, Z, Y)
        assert cate.shape == (len(Y),)


class TestBaseLearner:
    """Tests for base learner selection."""

    def test_get_base_learner(self):
        """Should return a model with fit/predict methods."""
        model = _get_base_learner()
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    def test_ols_fallback(self):
        """OLS fallback should work."""
        rng = np.random.default_rng(42)
        X = rng.standard_normal((100, 2))
        y = 0.5 * X[:, 0] + 0.3 * X[:, 1] + rng.standard_normal(100) * 0.1

        from pycie.causal_discovery.meta_learners import _OLSModel
        ols = _OLSModel()
        ols.fit(X, y)
        pred = ols.predict(X)
        assert pred.shape == (100,)
        # R^2 should be high for this simple linear DGP
        r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        assert r2 > 0.8
