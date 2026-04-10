"""Instrumental Variable Estimator unit tests.

Tests for IVEstimator.estimate_2sls, identify_instruments,
and module-level convenience functions.
"""

import pytest
import numpy as np
import pandas as pd

from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection, CausalEffect,
)
from pycie.causal_discovery.iv_estimator import (
    IVEstimator,
    identify_instruments,
    estimate_iv,
)


def _make_iv_graph():
    """Graph with a valid instrument:
    Z -> X -> Y, Z -> Y (confounded)
    W -> X (instrument W affects only X)
    """
    return CausalGraph(
        nodes=['W', 'X', 'Y', 'Z'],
        edges=[
            CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='W', target='X', direction=EdgeDirection.DIRECTED),
        ]
    )


def _make_iv_data(rng=None):
    """Generate data consistent with _make_iv_graph.

    W -> X -> Y
    Z -> X, Z -> Y  (confounder)
    """
    if rng is None:
        rng = np.random.default_rng(42)
    n = 1000
    W = rng.standard_normal(n)
    Z = rng.standard_normal(n)
    # True effect of X on Y = 0.7
    X = 0.5 * W + 0.4 * Z + 0.3 * rng.standard_normal(n)
    Y = 0.7 * X + 0.3 * Z + 0.3 * rng.standard_normal(n)
    return pd.DataFrame({'W': W, 'X': X, 'Y': Y, 'Z': Z})


class TestIVEstimator2SLS:
    """Tests for IVEstimator.estimate_2sls."""

    def test_basic_2sls(self):
        graph = _make_iv_graph()
        data = _make_iv_data()
        estimator = IVEstimator(graph)
        effect = estimator.estimate_2sls(
            treatment='X', outcome='Y', data=data,
            instruments=['W'],
        )

        assert isinstance(effect, CausalEffect)
        assert effect.estimation_method == '2SLS'
        assert effect.identification_method == 'iv'
        assert effect.sample_size == len(data)
        # The true effect is 0.7, IV should be reasonably close
        assert abs(effect.estimate - 0.7) < 0.3

    def test_2sls_with_covariates(self):
        graph = _make_iv_graph()
        data = _make_iv_data()
        estimator = IVEstimator(graph)
        effect = estimator.estimate_2sls(
            treatment='X', outcome='Y', data=data,
            instruments=['W'],
            covariates=['Z'],
        )
        assert isinstance(effect, CausalEffect)
        assert abs(effect.estimate - 0.7) < 0.3

    def test_2sls_confidence_interval(self):
        graph = _make_iv_graph()
        data = _make_iv_data()
        estimator = IVEstimator(graph)
        effect = estimator.estimate_2sls(
            treatment='X', outcome='Y', data=data, instruments=['W'],
        )
        ci_low, ci_high = effect.confidence_interval
        assert ci_low < effect.estimate < ci_high
        assert effect.standard_error > 0

    def test_2sls_empty_instruments_raises(self):
        graph = _make_iv_graph()
        data = _make_iv_data()
        estimator = IVEstimator(graph)
        with pytest.raises(ValueError, match="At least one instrument"):
            estimator.estimate_2sls(
                treatment='X', outcome='Y', data=data, instruments=[],
            )

    def test_2sls_missing_variable_raises(self):
        graph = _make_iv_graph()
        data = _make_iv_data()
        estimator = IVEstimator(graph)
        with pytest.raises(ValueError, match="not found in data"):
            estimator.estimate_2sls(
                treatment='X', outcome='Y', data=data,
                instruments=['NONEXISTENT'],
            )

    def test_2sls_weak_instrument_warning(self, caplog):
        """Weak instrument should produce a warning."""
        graph = _make_iv_graph()
        rng = np.random.default_rng(42)
        n = 500
        W = rng.standard_normal(n) * 0.01  # Very weak instrument
        Z = rng.standard_normal(n)
        X = 0.001 * W + 0.4 * Z + 0.5 * rng.standard_normal(n)
        Y = 0.7 * X + 0.3 * Z + 0.3 * rng.standard_normal(n)
        data = pd.DataFrame({'W': W, 'X': X, 'Y': Y, 'Z': Z})

        estimator = IVEstimator(graph)
        import logging
        with caplog.at_level(logging.WARNING):
            estimator.estimate_2sls(
                treatment='X', outcome='Y', data=data, instruments=['W'],
            )
        assert "Weak instruments detected" in caplog.text

    def test_2sls_adjustment_set(self):
        graph = _make_iv_graph()
        data = _make_iv_data()
        estimator = IVEstimator(graph)
        effect = estimator.estimate_2sls(
            treatment='X', outcome='Y', data=data, instruments=['W'],
        )
        adj = effect.adjustment_set
        assert adj.satisfies_backdoor is False
        assert adj.satisfies_frontdoor is False
        assert adj.identification_method == 'iv'
        assert adj.minimal is True


class TestIdentifyInstruments:
    """Tests for IVEstimator.identify_instruments and convenience function."""

    def test_identify_instrument(self):
        """W -> X, W should be identified as instrument for X->Y."""
        graph = _make_iv_graph()
        estimator = IVEstimator(graph)
        instruments = estimator.identify_instruments('X', 'Y')
        assert 'W' in instruments

    def test_identify_excludes_treatment_and_outcome(self):
        graph = _make_iv_graph()
        estimator = IVEstimator(graph)
        instruments = estimator.identify_instruments('X', 'Y')
        assert 'X' not in instruments
        assert 'Y' not in instruments

    def test_identify_excludes_confounder_parent_of_y(self):
        """Z is parent of both X and Y, should not be instrument."""
        graph = _make_iv_graph()
        estimator = IVEstimator(graph)
        instruments = estimator.identify_instruments('X', 'Y')
        # Z is parent of Y, so excluded
        assert 'Z' not in instruments

    def test_identify_excludes_descendants_of_treatment(self):
        """Z -> X -> Y -> D. D is descendant of X, not a valid instrument."""
        graph = CausalGraph(
            nodes=['Z', 'X', 'Y', 'D'],
            edges=[
                CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='Y', target='D', direction=EdgeDirection.DIRECTED),
            ]
        )
        estimator = IVEstimator(graph)
        instruments = estimator.identify_instruments('X', 'Y')
        assert 'D' not in instruments

    def test_convenience_function(self):
        graph = _make_iv_graph()
        instruments = identify_instruments(graph, 'X', 'Y')
        assert isinstance(instruments, list)
        assert 'W' in instruments

    def test_no_instruments_found(self):
        """Simple chain X -> Y with no instrument candidate."""
        graph = CausalGraph(
            nodes=['X', 'Y'],
            edges=[
                CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        instruments = identify_instruments(graph, 'X', 'Y')
        assert instruments == []


class TestEstimateIVConvenience:
    """Tests for estimate_iv convenience function."""

    def test_estimate_iv_auto_identify(self):
        """estimate_iv should auto-identify instruments."""
        graph = _make_iv_graph()
        data = _make_iv_data()
        effect = estimate_iv(graph, 'X', 'Y', data)
        assert isinstance(effect, CausalEffect)
        assert abs(effect.estimate - 0.7) < 0.3

    def test_estimate_iv_explicit_instruments(self):
        graph = _make_iv_graph()
        data = _make_iv_data()
        effect = estimate_iv(
            graph, 'X', 'Y', data, instruments=['W'],
        )
        assert isinstance(effect, CausalEffect)

    def test_estimate_iv_no_instruments_raises(self):
        graph = CausalGraph(
            nodes=['X', 'Y'],
            edges=[
                CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        data = pd.DataFrame({'X': [1, 2, 3], 'Y': [2, 4, 6]})
        with pytest.raises(ValueError, match="Cannot identify valid instruments"):
            estimate_iv(graph, 'X', 'Y', data)
