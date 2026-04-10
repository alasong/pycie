"""Multi-Effect Estimation Unit Tests

Tests for estimate_multi_effect, estimate_dose_response, and convenience functions.
"""

import pytest
import numpy as np
import pandas as pd

from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection, CausalEffect,
)
from pycie.causal_discovery.multi_effect import (
    estimate_multi_effect,
    estimate_dose_response,
    multi_effect,
    dose_response,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def multi_treatment_graph():
    """T1 -> Y, T2 -> Y, Z -> T1, Z -> T2, Z -> Y"""
    return CausalGraph(
        nodes=['T1', 'T2', 'Y', 'Z'],
        edges=[
            CausalEdge(source='T1', target='Y', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='T2', target='Y', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='T1', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='T2', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
        ]
    )


@pytest.fixture
def multi_outcome_graph():
    """T -> Y1, T -> Y2, Z -> T, Z -> Y1, Z -> Y2"""
    return CausalGraph(
        nodes=['T', 'Y1', 'Y2', 'Z'],
        edges=[
            CausalEdge(source='T', target='Y1', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='T', target='Y2', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='T', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='Y1', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='Y2', direction=EdgeDirection.DIRECTED),
        ]
    )


@pytest.fixture
def chain_graph_3():
    """A -> B -> C -> D"""
    return CausalGraph(
        nodes=['A', 'B', 'C', 'D'],
        edges=[
            CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='B', target='C', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='C', target='D', direction=EdgeDirection.DIRECTED),
        ]
    )


@pytest.fixture
def multi_treatment_data(rng):
    """Data: Z -> T1, Z -> T2, Z -> Y, T1 -> Y, T2 -> Y"""
    n = 500
    Z = rng.standard_normal(n)
    T1 = 0.5 * Z + 0.5 * rng.standard_normal(n)
    T2 = 0.3 * Z + 0.7 * rng.standard_normal(n)
    Y = 1.0 * T1 + 0.5 * T2 + 0.8 * Z + 0.3 * rng.standard_normal(n)
    return pd.DataFrame({'T1': T1, 'T2': T2, 'Y': Y, 'Z': Z})


@pytest.fixture
def multi_outcome_data(rng):
    """Data: Z -> T, Z -> Y1, Z -> Y2, T -> Y1, T -> Y2"""
    n = 500
    Z = rng.standard_normal(n)
    T = 0.6 * Z + 0.4 * rng.standard_normal(n)
    Y1 = 0.7 * T + 0.5 * Z + 0.3 * rng.standard_normal(n)
    Y2 = 0.4 * T + 0.3 * Z + 0.4 * rng.standard_normal(n)
    return pd.DataFrame({'T': T, 'Y1': Y1, 'Y2': Y2, 'Z': Z})


@pytest.fixture
def nonlinear_data(rng):
    """Data: T -> Y with quadratic relationship, Z confounds both"""
    n = 1000
    Z = rng.standard_normal(n)
    T = 0.5 * Z + rng.standard_normal(n)
    # Y = 2*T + 0.5*T^2 + 1.5*Z + noise
    Y = 2.0 * T + 0.5 * T ** 2 + 1.5 * Z + 0.5 * rng.standard_normal(n)
    return pd.DataFrame({'T': T, 'Y': Y, 'Z': Z})


# ---------------------------------------------------------------------------
# Test estimate_multi_effect
# ---------------------------------------------------------------------------

class TestEstimateMultiEffect:

    def test_multiple_treatments_single_outcome(self, multi_treatment_graph,
                                                 multi_treatment_data):
        """Multiple treatments, one outcome: returns per-pair + joint effect."""
        results = estimate_multi_effect(
            multi_treatment_graph,
            treatments=['T1', 'T2'],
            outcomes=['Y'],
            data=multi_treatment_data,
        )
        assert ('T1', 'Y') in results
        assert ('T2', 'Y') in results
        assert ('__joint__', 'Y') in results

        # T1 effect should be near 1.0
        t1_effect = results[('T1', 'Y')]
        assert isinstance(t1_effect, CausalEffect)
        assert abs(t1_effect.estimate - 1.0) < 0.2

        # T2 effect should be near 0.5
        t2_effect = results[('T2', 'Y')]
        assert abs(t2_effect.estimate - 0.5) < 0.2

    def test_single_treatment_multiple_outcomes(self, multi_outcome_graph,
                                                 multi_outcome_data):
        """One treatment, multiple outcomes: returns per-pair effects."""
        results = estimate_multi_effect(
            multi_outcome_graph,
            treatments=['T'],
            outcomes=['Y1', 'Y2'],
            data=multi_outcome_data,
        )
        assert ('T', 'Y1') in results
        assert ('T', 'Y2') in results
        # No joint effect when single treatment
        assert ('__joint__', 'Y1') not in results

        # T -> Y1 effect near 0.7
        assert abs(results[('T', 'Y1')].estimate - 0.7) < 0.2
        # T -> Y2 effect near 0.4
        assert abs(results[('T', 'Y2')].estimate - 0.4) < 0.2

    def test_multiple_treatments_multiple_outcomes(self, rng):
        """2 treatments x 2 outcomes: 4 effect estimates."""
        graph = CausalGraph(
            nodes=['T1', 'T2', 'Y1', 'Y2'],
            edges=[
                CausalEdge(source='T1', target='Y1', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='T1', target='Y2', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='T2', target='Y1', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='T2', target='Y2', direction=EdgeDirection.DIRECTED),
            ]
        )
        n = 300
        T1 = rng.standard_normal(n)
        T2 = rng.standard_normal(n)
        Y1 = 1.0 * T1 + 0.3 * T2 + rng.standard_normal(n) * 0.2
        Y2 = 0.5 * T1 + 0.8 * T2 + rng.standard_normal(n) * 0.2
        data = pd.DataFrame({'T1': T1, 'T2': T2, 'Y1': Y1, 'Y2': Y2})

        results = estimate_multi_effect(
            graph, ['T1', 'T2'], ['Y1', 'Y2'], data, adjustment_set=set()
        )
        assert len(results) == 4  # 2x2, no joint with >1 outcome
        assert ('T1', 'Y1') in results
        assert ('T1', 'Y2') in results
        assert ('T2', 'Y1') in results
        assert ('T2', 'Y2') in results

    def test_skip_same_treatment_and_outcome(self, chain_graph_3):
        """Pairs where treatment == outcome are skipped."""
        rng = np.random.default_rng(0)
        n = 100
        A = rng.standard_normal(n)
        B = 0.5 * A + rng.standard_normal(n) * 0.2
        C = 0.5 * B + rng.standard_normal(n) * 0.2
        D = 0.5 * C + rng.standard_normal(n) * 0.2
        data = pd.DataFrame({'A': A, 'B': B, 'C': C, 'D': D})

        results = estimate_multi_effect(
            chain_graph_3,
            treatments=['A', 'B'],
            outcomes=['A', 'B', 'D'],
            data=data,
        )
        # ('A', 'A') and ('B', 'B') should be skipped
        assert ('A', 'A') not in results
        assert ('B', 'B') not in results
        # But valid pairs exist
        assert ('A', 'D') in results

    def test_invalid_variable_raises(self, multi_treatment_graph,
                                      multi_treatment_data):
        """Variables not in graph raise ValueError."""
        with pytest.raises(ValueError, match="not found in graph"):
            estimate_multi_effect(
                multi_treatment_graph,
                treatments=['T1', 'INVALID'],
                outcomes=['Y'],
                data=multi_treatment_data,
            )

    def test_explicit_adjustment_set(self, multi_treatment_graph,
                                      multi_treatment_data):
        """Providing adjustment_set overrides auto-identification."""
        results = estimate_multi_effect(
            multi_treatment_graph,
            treatments=['T1', 'T2'],
            outcomes=['Y'],
            data=multi_treatment_data,
            adjustment_set={'Z'},
        )
        assert ('T1', 'Y') in results
        assert ('T2', 'Y') in results
        assert results[('T1', 'Y')].adjustment_set.variables == ['Z']

    def test_bayesian_method(self, multi_treatment_graph, multi_treatment_data):
        """Bayesian estimation method works."""
        results = estimate_multi_effect(
            multi_treatment_graph,
            treatments=['T1'],
            outcomes=['Y'],
            data=multi_treatment_data,
            method='Bayesian',
        )
        assert ('T1', 'Y') in results
        assert results[('T1', 'Y')].estimation_method == 'Bayesian'


# ---------------------------------------------------------------------------
# Test estimate_dose_response
# ---------------------------------------------------------------------------

class TestEstimateDoseResponse:

    def test_linear_dose_response(self, rng):
        """Linear relationship: constant marginal effect across doses."""
        graph = CausalGraph(
            nodes=['T', 'Y'],
            edges=[
                CausalEdge(source='T', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        n = 500
        T = rng.uniform(-2, 2, n)
        Y = 3.0 * T + rng.standard_normal(n) * 0.1
        data = pd.DataFrame({'T': T, 'Y': Y})

        results = estimate_dose_response(
            graph, 'T', 'Y', data, adjustment_set=set(), n_doses=10
        )
        assert len(results) == 10

        # All effects should be close to 3.0
        for dose, effect, se in results:
            assert abs(effect - 3.0) < 0.3
            assert se >= 0

    def test_nonlinear_dose_response(self, nonlinear_data):
        """Quadratic relationship: marginal effect varies with dose."""
        graph = CausalGraph(
            nodes=['T', 'Y', 'Z'],
            edges=[
                CausalEdge(source='Z', target='T', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='T', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )

        results = estimate_dose_response(
            graph, 'T', 'Y', nonlinear_data,
            adjustment_set={'Z'}, n_doses=20
        )
        assert len(results) == 20

        # Marginal effects should increase with T (quadratic => linear ME)
        effects = [r[1] for r in results]
        # Effects should be monotonically increasing (since d^2Y/dT^2 = 1 > 0)
        # Check first vs last: last should be larger
        assert effects[-1] > effects[0]

    def test_invalid_variable_raises(self, rng):
        """Invalid treatment variable raises ValueError."""
        graph = CausalGraph(
            nodes=['T', 'Y'],
            edges=[
                CausalEdge(source='T', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        data = pd.DataFrame({'T': rng.standard_normal(100), 'Y': rng.standard_normal(100)})

        with pytest.raises(ValueError, match="not found in graph"):
            estimate_dose_response(graph, 'INVALID', 'Y', data)

    def test_dose_values_span_range(self, rng):
        """Dose values should span the observed treatment range."""
        graph = CausalGraph(
            nodes=['T', 'Y'],
            edges=[
                CausalEdge(source='T', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        n = 200
        T = np.linspace(5, 15, n)  # exact endpoints
        Y = 2.0 * T + rng.standard_normal(n)
        data = pd.DataFrame({'T': T, 'Y': Y})

        results = estimate_dose_response(
            graph, 'T', 'Y', data, adjustment_set=set(), n_doses=5
        )
        dose_values = [r[0] for r in results]
        assert dose_values[0] == pytest.approx(5.0, abs=0.01)
        assert dose_values[-1] == pytest.approx(15.0, abs=0.01)

    def test_empty_adjustment_set_valid(self, rng):
        """When no backdoor paths exist, empty adjustment set works."""
        # Simple direct effect: T -> Y, no confounders
        graph = CausalGraph(
            nodes=['T', 'Y'],
            edges=[
                CausalEdge(source='T', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        n = 200
        T = rng.standard_normal(n)
        Y = 2.0 * T + rng.standard_normal(n) * 0.2
        data = pd.DataFrame({'T': T, 'Y': Y})

        # Empty adjustment set is valid (no backdoor paths)
        results = estimate_dose_response(graph, 'T', 'Y', data)
        assert len(results) > 0
        # Effects should be close to 2.0
        for dose, effect, se in results:
            assert abs(effect - 2.0) < 0.5


# ---------------------------------------------------------------------------
# Test convenience functions
# ---------------------------------------------------------------------------

class TestConvenienceFunctions:

    def test_multi_effect_no_graph(self, rng):
        """multi_effect without a graph uses no adjustment."""
        n = 300
        T1 = rng.standard_normal(n)
        T2 = rng.standard_normal(n)
        Y = 1.0 * T1 + 0.5 * T2 + rng.standard_normal(n) * 0.2
        data = pd.DataFrame({'T1': T1, 'T2': T2, 'Y': Y})

        results = multi_effect(['T1', 'T2'], ['Y'], data)
        assert ('T1', 'Y') in results
        assert ('T2', 'Y') in results
        assert abs(results[('T1', 'Y')].estimate - 1.0) < 0.2
        assert abs(results[('T2', 'Y')].estimate - 0.5) < 0.2

    def test_multi_effect_with_graph(self, multi_treatment_graph,
                                      multi_treatment_data):
        """multi_effect delegates to estimate_multi_effect when graph provided."""
        results = multi_effect(
            ['T1', 'T2'], ['Y'],
            data=multi_treatment_data,
            graph=multi_treatment_graph,
        )
        assert ('T1', 'Y') in results
        assert ('T2', 'Y') in results

    def test_dose_response_no_graph(self, rng):
        """dose_response without a graph fits polynomial regression."""
        n = 500
        T = rng.uniform(-3, 3, n)
        Y = 2.0 * T + 0.3 * T ** 2 + rng.standard_normal(n) * 0.2
        data = pd.DataFrame({'T': T, 'Y': Y})

        results = dose_response('T', 'Y', data, n_doses=10)
        assert len(results) == 10
        # All entries are (dose, effect, se)
        for dose, effect, se in results:
            assert isinstance(dose, float)
            assert isinstance(effect, float)
            assert isinstance(se, float)
            assert se >= 0

    def test_dose_response_with_graph(self, rng):
        """dose_response delegates to estimate_dose_response when graph provided."""
        graph = CausalGraph(
            nodes=['T', 'Y', 'Z'],
            edges=[
                CausalEdge(source='Z', target='T', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='T', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        n = 300
        Z = rng.standard_normal(n)
        T = 0.5 * Z + rng.standard_normal(n)
        Y = 1.5 * T + 0.8 * Z + rng.standard_normal(n) * 0.3
        data = pd.DataFrame({'T': T, 'Y': Y, 'Z': Z})

        results = dose_response('T', 'Y', data, graph=graph, n_doses=5)
        assert len(results) == 5
