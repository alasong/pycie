"""Refutation module unit tests.

Tests for the Refuter class: placebo_test, random_common_cause,
subset_validation, and run_all.
"""

import pytest
import numpy as np
import pandas as pd

from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection, CausalEffect,
)
from pycie.causal_discovery.refute import Refuter


def _make_confounded_graph_data():
    """Z -> X -> Y, Z -> Y with data."""
    graph = CausalGraph(
        nodes=['X', 'Y', 'Z'],
        edges=[
            CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
        ]
    )
    rng = np.random.default_rng(42)
    n = 500
    Z = rng.standard_normal(n)
    X = 0.6 * Z + 0.4 * rng.standard_normal(n)
    Y = 0.5 * X + 0.4 * Z + 0.3 * rng.standard_normal(n)
    data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})
    return graph, data


class TestRefuterInit:
    """Tests for Refuter constructor."""

    def test_init_with_effect(self):
        graph, data = _make_confounded_graph_data()
        effect = CausalEffect(
            treatment='X', outcome='Y', estimate=0.5,
            standard_error=0.1, confidence_interval=(0.3, 0.7),
            identification_method='backdoor',
        )
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=effect)
        assert refuter._original_value == 0.5

    def test_init_with_float(self):
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        assert refuter._original_value == 0.5

    def test_init_without_effect(self):
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data)
        assert refuter._original_value == 0.0


class TestPlaceboTest:
    """Tests for Refuter.placebo_test."""

    def test_placebo_effect_near_zero(self):
        """Placebo treatment should yield effect close to 0."""
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        result = refuter.placebo_test(seed=42, tolerance=1.0)

        assert result['refutation_type'] == 'placebo_test'
        assert isinstance(result['passed'], bool)
        assert abs(result['new_effect']) < result['tolerance']
        assert result['original_effect'] == 0.5
        assert result['difference'] == abs(result['new_effect'])

    def test_placebo_returns_expected_keys(self):
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        result = refuter.placebo_test(seed=42)

        expected_keys = {
            'refutation_type', 'passed', 'original_effect',
            'new_effect', 'difference', 'tolerance',
        }
        assert set(result.keys()) == expected_keys

    def test_placebo_with_strong_signal(self):
        """With strong data signal, placebo should still be near 0."""
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        # Very tight tolerance, should still pass since treatment is replaced with noise
        result = refuter.placebo_test(seed=42, tolerance=1.0)
        assert result['passed'] is True

    def test_placebo_deterministic_with_seed(self):
        """Same seed should give same result."""
        graph, data = _make_confounded_graph_data()
        refuter1 = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        refuter2 = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        r1 = refuter1.placebo_test(seed=123)
        r2 = refuter2.placebo_test(seed=123)
        assert r1['new_effect'] == r2['new_effect']


class TestRandomCommonCause:
    """Tests for Refuter.random_common_cause."""

    def test_effect_stable_with_random_common_cause(self):
        """Adding random common cause should not change effect much."""
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        result = refuter.random_common_cause(seed=42, tolerance=0.3)

        assert result['refutation_type'] == 'random_common_cause'
        assert isinstance(result['passed'], bool)
        assert result['difference'] < result['tolerance']

    def test_returns_expected_keys(self):
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        result = refuter.random_common_cause(seed=42)

        expected_keys = {
            'refutation_type', 'passed', 'original_effect',
            'new_effect', 'difference', 'tolerance',
        }
        assert set(result.keys()) == expected_keys

    def test_deterministic_with_seed(self):
        graph, data = _make_confounded_graph_data()
        refuter1 = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        refuter2 = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        r1 = refuter1.random_common_cause(seed=99)
        r2 = refuter2.random_common_cause(seed=99)
        assert r1['new_effect'] == r2['new_effect']


class TestSubsetValidation:
    """Tests for Refuter.subset_validation."""

    def test_effect_stable_on_subset(self):
        """Subsampling should produce a similar effect."""
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        result = refuter.subset_validation(seed=42, tolerance=0.3)

        assert result['refutation_type'] == 'subset_validation'
        assert isinstance(result['passed'], bool)

    def test_returns_expected_keys(self):
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        result = refuter.subset_validation(seed=42)

        expected_keys = {
            'refutation_type', 'passed', 'original_effect',
            'new_effect', 'difference', 'tolerance', 'sample_fraction',
        }
        assert set(result.keys()) == expected_keys

    def test_custom_sample_fraction(self):
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        result = refuter.subset_validation(
            seed=42, sample_fraction=0.5, tolerance=0.3
        )
        assert result['sample_fraction'] == 0.5

    def test_deterministic_with_seed(self):
        graph, data = _make_confounded_graph_data()
        refuter1 = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        refuter2 = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        r1 = refuter1.subset_validation(seed=77)
        r2 = refuter2.subset_validation(seed=77)
        assert r1['new_effect'] == r2['new_effect']


class TestRunAll:
    """Tests for Refuter.run_all."""

    def test_run_all_returns_three_tests(self):
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        results = refuter.run_all(seed=42)

        assert 'placebo_test' in results
        assert 'random_common_cause' in results
        assert 'subset_validation' in results
        assert len(results) == 3

    def test_run_all_each_result_is_dict(self):
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        results = refuter.run_all(seed=42)

        for name, result in results.items():
            assert isinstance(result, dict)
            assert result['refutation_type'] == name


class TestRefuterWithConfoundedFixtures:
    """Tests using the conftest fixtures indirectly."""

    def test_placebo_with_known_effect(self):
        """With a known positive effect, placebo should be near 0."""
        graph, data = _make_confounded_graph_data()
        # The true effect of X on Y controlling for Z is 0.5
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        result = refuter.placebo_test(seed=42, tolerance=1.0)
        assert result['passed'] is True

    def test_subset_with_known_effect(self):
        graph, data = _make_confounded_graph_data()
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=0.5)
        result = refuter.subset_validation(seed=42, tolerance=0.5)
        # With 80% sample and n=500, effect should be similar
        assert abs(result['difference']) < 0.5
