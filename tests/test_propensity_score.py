"""Propensity Score module unit tests.

Tests for estimate_propensity_score, estimate_ate_weighted (IPTW),
estimate_ate_matched, and convenience functions.
"""

import pytest
import numpy as np
import pandas as pd

from pycie.causal_discovery.types import CausalEffect
from pycie.causal_discovery.propensity_score import (
    estimate_propensity_score,
    estimate_ate_weighted,
    estimate_ate_matched,
    propensity_score_weighting,
    propensity_score_matching,
)


def _make_ps_data(rng=None):
    """Generate binary treatment data with confounding.

    Z is a confounder.
    P(T=1|Z) follows logistic model.
    Y = 0.5 * T + 0.3 * Z + noise (true ATE = 0.5)
    """
    if rng is None:
        rng = np.random.default_rng(42)
    n = 1000
    Z = rng.standard_normal(n)
    # Propensity model: logit P(T=1|Z) = 0.5 * Z
    logit_p = 0.5 * Z
    p = 1 / (1 + np.exp(-logit_p))
    T = (rng.random(n) < p).astype(float)
    Y = 0.5 * T + 0.3 * Z + 0.3 * rng.standard_normal(n)
    return pd.DataFrame({'T': T, 'Y': Y, 'Z': Z})


class TestEstimatePropensityScore:
    """Tests for estimate_propensity_score."""

    def test_returns_correct_shape(self):
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        assert isinstance(ps, np.ndarray)
        assert ps.shape == (len(data),)

    def test_clipped_to_valid_range(self):
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        assert np.all(ps >= 1e-5)
        assert np.all(ps <= 1 - 1e-5)

    def test_with_custom_model(self):
        from sklearn.linear_model import LogisticRegression
        data = _make_ps_data()
        model = LogisticRegression(solver='lbfgs', max_iter=500)
        ps = estimate_propensity_score('T', ['Z'], data, model=model)
        assert isinstance(ps, np.ndarray)
        assert len(ps) == len(data)

    def test_multiple_confounders(self):
        rng = np.random.default_rng(42)
        n = 1000
        Z1 = rng.standard_normal(n)
        Z2 = rng.standard_normal(n)
        logit_p = 0.3 * Z1 + 0.2 * Z2
        p = 1 / (1 + np.exp(-logit_p))
        T = (rng.random(n) < p).astype(float)
        Y = 0.5 * T + 0.3 * Z1 + 0.2 * Z2 + rng.standard_normal(n) * 0.3
        data = pd.DataFrame({'T': T, 'Y': Y, 'Z1': Z1, 'Z2': Z2})
        ps = estimate_propensity_score('T', ['Z1', 'Z2'], data)
        assert len(ps) == n


class TestEstimateATEWeighted:
    """Tests for estimate_ate_weighted (IPTW)."""

    def test_iptw_estimate_close_to_true(self):
        """IPTW should recover ATE close to 0.5."""
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        result = estimate_ate_weighted('T', 'Y', ps, data, method='IPTW')

        assert isinstance(result, CausalEffect)
        assert result.identification_method == 'propensity_score_weighting'
        assert result.estimation_method.startswith('IPTW')
        # With n=1000, should be within 0.2 of true ATE=0.5
        assert abs(result.estimate - 0.5) < 0.2
        assert result.standard_error > 0

    def test_confidence_interval(self):
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        result = estimate_ate_weighted('T', 'Y', ps, data)
        ci_low, ci_high = result.confidence_interval
        assert ci_low < result.estimate < ci_high

    def test_unknown_method_raises(self):
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        with pytest.raises(ValueError, match="Unknown weighting method"):
            estimate_ate_weighted('T', 'Y', ps, data, method='INVALID')

    def test_adjustment_set(self):
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        result = estimate_ate_weighted('T', 'Y', ps, data)
        assert result.adjustment_set.satisfies_backdoor is True
        assert result.adjustment_set.satisfies_frontdoor is False


class TestEstATEMatched:
    """Tests for estimate_ate_matched."""

    def test_matching_estimate_reasonable(self):
        """Matching should produce an ATE in the right direction."""
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        result = estimate_ate_matched('T', 'Y', ps, data, n_neighbors=1)

        assert isinstance(result, CausalEffect)
        assert result.identification_method == 'propensity_score_matching'
        assert result.estimation_method.startswith('Matching')
        # True ATE = 0.5, matching should be in the right direction
        assert result.estimate > 0

    def test_matching_with_caliper(self):
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        result = estimate_ate_matched('T', 'Y', ps, data, caliper=0.2)
        assert isinstance(result, CausalEffect)

    def test_matching_too_tight_caliper_raises(self):
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        with pytest.raises(ValueError, match="No matches found within caliper"):
            estimate_ate_matched('T', 'Y', ps, data, caliper=1e-10)

    def test_matching_all_treated_raises(self):
        """If all units are treated, no control group for matching."""
        rng = np.random.default_rng(42)
        n = 100
        data = pd.DataFrame({
            'T': np.ones(n),
            'Y': rng.standard_normal(n),
            'Z': rng.standard_normal(n),
        })
        # Use pre-generated scores since LogisticRegression fails on single-class
        ps = np.full(n, 0.5)
        with pytest.raises(ValueError, match="Both treatment and control"):
            estimate_ate_matched('T', 'Y', ps, data)

    def test_matching_all_control_raises(self):
        """If all units are control, no treated group for matching."""
        rng = np.random.default_rng(42)
        n = 100
        data = pd.DataFrame({
            'T': np.zeros(n),
            'Y': rng.standard_normal(n),
            'Z': rng.standard_normal(n),
        })
        ps = np.full(n, 0.5)
        with pytest.raises(ValueError, match="Both treatment and control"):
            estimate_ate_matched('T', 'Y', ps, data)

    def test_matching_sample_size(self):
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        result = estimate_ate_matched('T', 'Y', ps, data, n_neighbors=1)
        assert result.sample_size > 0

    def test_matching_n_neighbors_3(self):
        data = _make_ps_data()
        ps = estimate_propensity_score('T', ['Z'], data)
        result = estimate_ate_matched('T', 'Y', ps, data, n_neighbors=3)
        assert isinstance(result, CausalEffect)


class TestConvenienceFunctions:
    """Tests for module-level convenience functions."""

    def test_propensity_score_weighting(self):
        data = _make_ps_data()
        result = propensity_score_weighting('T', 'Y', ['Z'], data)
        assert isinstance(result, CausalEffect)
        assert abs(result.estimate - 0.5) < 0.3

    def test_propensity_score_matching(self):
        data = _make_ps_data()
        result = propensity_score_matching('T', 'Y', ['Z'], data)
        assert isinstance(result, CausalEffect)
        assert result.estimate > 0  # right direction

    def test_propensity_score_matching_with_caliper(self):
        data = _make_ps_data()
        result = propensity_score_matching('T', 'Y', ['Z'], data, caliper=0.3)
        assert isinstance(result, CausalEffect)
