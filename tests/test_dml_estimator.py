"""Double/Debiased Machine Learning Estimator unit tests.

Tests for DoubleMLEstimator.estimate_effect and estimate_dml.
"""

import pytest
import numpy as np
import pandas as pd

from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection, CausalEffect,
)
from pycie.causal_discovery.dml_estimator import (
    DoubleMLEstimator,
    estimate_dml,
)


def _make_dml_data(true_effect=0.5, rng=None):
    """Generate confounded data for DML testing.

    Z -> X -> Y
    Z -> Y

    The true effect of X on Y (controlling for Z) = true_effect.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    n = 1000
    Z = rng.standard_normal(n)
    X = 0.6 * Z + 0.4 * rng.standard_normal(n)
    Y = true_effect * X + 0.4 * Z + 0.3 * rng.standard_normal(n)
    return pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})


def _make_dml_graph():
    return CausalGraph(
        nodes=['X', 'Y', 'Z'],
        edges=[
            CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
        ]
    )


class TestDoubleMLEstimator:
    """Tests for DoubleMLEstimator.estimate_effect."""

    def test_dml_with_known_effect(self):
        """DML should recover an effect close to the known true effect."""
        graph = _make_dml_graph()
        data = _make_dml_data(true_effect=0.5)
        estimator = DoubleMLEstimator(graph, n_folds=5, random_state=42)
        effect = estimator.estimate_effect(
            treatment='X', outcome='Y', data=data,
            adjustment_set={'Z'},
        )
        assert isinstance(effect, CausalEffect)
        assert effect.estimation_method == 'DML'
        # Should be within 0.3 of true effect=0.5
        assert abs(effect.estimate - 0.5) < 0.3

    def test_dml_confidence_interval(self):
        graph = _make_dml_graph()
        data = _make_dml_data(true_effect=0.5)
        estimator = DoubleMLEstimator(graph, n_folds=5, random_state=42)
        effect = estimator.estimate_effect(
            treatment='X', outcome='Y', data=data,
            adjustment_set={'Z'},
        )
        ci_low, ci_high = effect.confidence_interval
        assert ci_low < effect.estimate < ci_high

    def test_dml_standard_error_positive(self):
        graph = _make_dml_graph()
        data = _make_dml_data()
        estimator = DoubleMLEstimator(graph, n_folds=5, random_state=42)
        effect = estimator.estimate_effect(
            treatment='X', outcome='Y', data=data,
            adjustment_set={'Z'},
        )
        assert effect.standard_error >= 0

    def test_dml_sample_size(self):
        graph = _make_dml_graph()
        data = _make_dml_data()
        estimator = DoubleMLEstimator(graph, n_folds=5, random_state=42)
        effect = estimator.estimate_effect(
            treatment='X', outcome='Y', data=data,
            adjustment_set={'Z'},
        )
        assert effect.sample_size == len(data)

    def test_dml_adjustment_set(self):
        graph = _make_dml_graph()
        data = _make_dml_data()
        estimator = DoubleMLEstimator(graph, n_folds=5, random_state=42)
        effect = estimator.estimate_effect(
            treatment='X', outcome='Y', data=data,
            adjustment_set={'Z'},
        )
        assert effect.adjustment_set.satisfies_backdoor is True
        assert effect.adjustment_set.satisfies_frontdoor is False
        assert 'Z' in effect.adjustment_set.variables

    def test_dml_with_linear_regression_nuisance(self):
        """Using LinearRegression as nuisance model should work."""
        graph = _make_dml_graph()
        data = _make_dml_data(true_effect=0.5)
        from sklearn.linear_model import LinearRegression
        estimator = DoubleMLEstimator(
            graph, nuisance_model=LinearRegression(), n_folds=5, random_state=42
        )
        effect = estimator.estimate_effect(
            treatment='X', outcome='Y', data=data,
            adjustment_set={'Z'},
        )
        assert isinstance(effect, CausalEffect)
        # Linear nuisance should be very accurate for linear DGP
        assert abs(effect.estimate - 0.5) < 0.2

    def test_dml_auto_identify_adjustment(self):
        """Without explicit adjustment set, should auto-identify from graph."""
        graph = _make_dml_graph()
        data = _make_dml_data(true_effect=0.5)
        estimator = DoubleMLEstimator(graph, n_folds=5, random_state=42)
        effect = estimator.estimate_effect(
            treatment='X', outcome='Y', data=data,
        )
        assert isinstance(effect, CausalEffect)
        assert abs(effect.estimate - 0.5) < 0.5

    def test_dml_large_effect(self):
        """DML should handle large effects."""
        graph = _make_dml_graph()
        data = _make_dml_data(true_effect=2.0)
        estimator = DoubleMLEstimator(
            graph, nuisance_model=None, n_folds=5, random_state=42
        )
        effect = estimator.estimate_effect(
            treatment='X', outcome='Y', data=data,
            adjustment_set={'Z'},
        )
        assert abs(effect.estimate - 2.0) < 0.5

    def test_dml_negative_effect(self):
        """DML should handle negative effects."""
        graph = _make_dml_graph()
        data = _make_dml_data(true_effect=-0.5)
        estimator = DoubleMLEstimator(graph, n_folds=5, random_state=42)
        effect = estimator.estimate_effect(
            treatment='X', outcome='Y', data=data,
            adjustment_set={'Z'},
        )
        assert effect.estimate < 0
        assert abs(effect.estimate - (-0.5)) < 0.3

    def test_dml_deterministic_treatment_raises(self):
        """If treatment is a constant function of confounders, residual variance ~0."""
        graph = _make_dml_graph()
        # Treatment is constant -- no variation beyond what confounders explain
        rng = np.random.default_rng(42)
        n = 500
        Z = rng.standard_normal(n)
        X = np.ones(n)  # constant treatment
        Y = 0.5 * X + 0.4 * Z + rng.standard_normal(n) * 0.3
        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})
        from sklearn.linear_model import LinearRegression
        estimator = DoubleMLEstimator(
            graph, nuisance_model=LinearRegression(), n_folds=5, random_state=42
        )
        with pytest.raises(ValueError, match="Zero residual variance"):
            estimator.estimate_effect(
                treatment='X', outcome='Y', data=data,
                adjustment_set={'Z'},
            )


class TestEstimateDMLConvenience:
    """Tests for estimate_dml convenience function."""

    def test_estimate_dml_basic(self):
        graph = _make_dml_graph()
        data = _make_dml_data(true_effect=0.5)
        effect = estimate_dml(
            graph, 'X', 'Y', data,
            adjustment_set={'Z'}, n_folds=5, random_state=42,
        )
        assert isinstance(effect, CausalEffect)
        assert abs(effect.estimate - 0.5) < 0.3

    def test_estimate_dml_auto_adjustment(self):
        graph = _make_dml_graph()
        data = _make_dml_data(true_effect=0.5)
        effect = estimate_dml(graph, 'X', 'Y', data, random_state=42)
        assert isinstance(effect, CausalEffect)
