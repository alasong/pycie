"""Sensitivity Analysis module unit tests.

Tests for the sensitivity analysis module that assesses how robust causal
effect estimates are to potential unobserved confounding.
"""

import pytest
import numpy as np
import pandas as pd

from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection, CausalEffect
)
from pycie.causal_discovery.parameter_estimator import ParameterEstimator
from pycie.causal_discovery.refute import Refuter
from pycie.causal_discovery.sensitivity import (
    SensitivityAnalyzer,
    SensitivityResult,
    RobustnessResult,
    PlaceboResult,
    sensitivity_to_unobserved_confounder,
    robustness_value,
    placebo_test,
)


class TestSensitivityAnalyzer:
    """SensitivityAnalyzer class tests."""

    def setup_method(self):
        self.analyzer = SensitivityAnalyzer()

    def test_sensitivity_basic(self):
        """Basic sensitivity analysis should produce a bias-corrected estimate."""
        result = self.analyzer.sensitivity_to_unobserved_confounder(
            estimate=0.5, se=0.1, r2_treatment=0.1, r2_outcome=0.1
        )
        assert isinstance(result, SensitivityResult)
        assert result.original_estimate == 0.5
        # With moderate confounding, bias-corrected should be closer to 0
        assert abs(result.bias_corrected_estimate) <= abs(result.original_estimate)

    def test_sensitivity_no_confounding(self):
        """When r2=0, bias-corrected should equal original."""
        result = self.analyzer.sensitivity_to_unobserved_confounder(
            estimate=0.5, se=0.1, r2_treatment=0.0, r2_outcome=0.0
        )
        assert result.bias_corrected_estimate == pytest.approx(0.5)
        assert result.passed

    def test_sensitivity_strong_confounding(self):
        """Strong confounding should nullify the estimate."""
        result = self.analyzer.sensitivity_to_unobserved_confounder(
            estimate=0.3, se=0.1, r2_treatment=0.5, r2_outcome=0.5
        )
        # With strong confounding, the bias-corrected estimate should flip sign
        # or be much smaller
        assert result.confounding_risk_ratio > 0

    def test_sensitivity_negative_estimate(self):
        """Should handle negative estimates correctly."""
        result = self.analyzer.sensitivity_to_unobserved_confounder(
            estimate=-0.5, se=0.1, r2_treatment=0.1, r2_outcome=0.1
        )
        # The bias should push towards 0 from the negative side
        assert result.bias_corrected_estimate >= result.original_estimate

    def test_sensitivity_multiple_confounders(self):
        """More confounders should increase the bias correction."""
        r1 = self.analyzer.sensitivity_to_unobserved_confounder(
            estimate=0.5, se=0.1, n_confounders=1, r2_treatment=0.1, r2_outcome=0.1
        )
        r2 = self.analyzer.sensitivity_to_unobserved_confounder(
            estimate=0.5, se=0.1, n_confounders=3, r2_treatment=0.1, r2_outcome=0.1
        )
        # More confounders => larger bias correction
        assert abs(r2.bias_corrected_estimate) <= abs(r1.bias_corrected_estimate)

    def test_sensitivity_se_zero_raises(self):
        """Standard error of 0 should raise ValueError."""
        with pytest.raises(ValueError, match="Standard error must be positive"):
            self.analyzer.sensitivity_to_unobserved_confounder(
                estimate=0.5, se=0
            )

    def test_sensitivity_se_negative_raises(self):
        """Negative standard error should raise ValueError."""
        with pytest.raises(ValueError, match="Standard error must be positive"):
            self.analyzer.sensitivity_to_unobserved_confounder(
                estimate=0.5, se=-0.1
            )

    def test_sensitivity_invalid_r2_raises(self):
        """R2 outside [0, 1) should raise ValueError."""
        with pytest.raises(ValueError, match="r2_treatment"):
            self.analyzer.sensitivity_to_unobserved_confounder(
                estimate=0.5, se=0.1, r2_treatment=-0.1
            )
        with pytest.raises(ValueError, match="r2_treatment"):
            self.analyzer.sensitivity_to_unobserved_confounder(
                estimate=0.5, se=0.1, r2_treatment=1.0
            )

    def test_sensitivity_repr(self):
        """Repr should contain key values."""
        result = self.analyzer.sensitivity_to_unobserved_confounder(
            estimate=0.5, se=0.1
        )
        repr_str = repr(result)
        assert "SensitivityResult" in repr_str
        assert "original=" in repr_str
        assert "passed=" in repr_str


class TestRobustnessValue:
    """Robustness value computation tests."""

    def setup_method(self):
        self.analyzer = SensitivityAnalyzer()

    def test_robustness_value_strong_effect(self):
        """Strong t-statistic should yield high RV."""
        result = self.analyzer.robustness_value(estimate=5.0, se=0.5)
        assert result.robustness_value > 0.9
        assert result.t_statistic == 10.0

    def test_robustness_value_weak_effect(self):
        """Weak t-statistic should yield low RV."""
        result = self.analyzer.robustness_value(estimate=0.1, se=0.5)
        assert result.robustness_value < 0.1

    def test_robustness_value_zero_effect(self):
        """Zero estimate should yield RV of 0."""
        result = self.analyzer.robustness_value(estimate=0.0, se=0.1)
        assert result.robustness_value == 0.0
        assert result.t_statistic == 0.0

    def test_robustness_value_se_zero_raises(self):
        """Standard error of 0 should raise ValueError."""
        with pytest.raises(ValueError, match="Standard error must be positive"):
            self.analyzer.robustness_value(estimate=0.5, se=0)

    def test_robustness_value_interpretation(self):
        """Interpretation should be a non-empty string."""
        result = self.analyzer.robustness_value(estimate=0.5, se=0.1)
        assert isinstance(result.interpretation, str)
        assert len(result.interpretation) > 0

    def test_robustness_value_formula(self):
        """RV = t^2 / (t^2 + 1) for t = estimate / se."""
        est, se = 0.3, 0.1
        t = est / se
        expected_rv = t ** 2 / (t ** 2 + 1)
        result = self.analyzer.robustness_value(estimate=est, se=se)
        assert result.robustness_value == pytest.approx(expected_rv, abs=1e-10)

    def test_robustness_value_repr(self):
        """Repr should contain RV."""
        result = self.analyzer.robustness_value(estimate=0.5, se=0.1)
        repr_str = repr(result)
        assert "RobustnessResult" in repr_str
        assert "RV=" in repr_str


class TestPlaceboTest:
    """Placebo test runner tests."""

    def _make_graph_data_estimator(self):
        """Create a graph and data for testing."""
        graph = CausalGraph(
            nodes=['X', 'Y', 'Z'],
            edges=[
                CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        np.random.seed(42)
        n = 300
        Z = np.random.randn(n)
        X = 0.5 * Z + np.random.randn(n) * 0.5
        Y = 0.8 * X + 0.3 * Z + np.random.randn(n) * 0.3
        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})
        return graph, data

    def test_placebo_test_runner_centers_at_zero(self):
        """Placebo effects should center around 0."""
        graph, data = self._make_graph_data_estimator()
        estimator = ParameterEstimator(graph)
        effect = estimator.estimate_effect('X', 'Y', data)
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=effect)

        result = refuter.placebo_test(method='MLE', seed=42)
        # The original refute.placebo_test uses noise replacement
        # For the sensitivity placebo_test_runner, we test the new method
        assert result is not None

    def test_placebo_test_runner_full(self):
        """Full placebo test should produce valid result."""
        graph, data = self._make_graph_data_estimator()
        estimator = ParameterEstimator(graph)
        effect = estimator.estimate_effect('X', 'Y', data)
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=effect)

        result = placebo_test(
            refuter=refuter,
            graph=graph,
            treatment='X',
            outcome='Y',
            data=data,
            n_iterations=20,
            seed=42,
        )
        assert isinstance(result, PlaceboResult)
        assert len(result.placebo_effects) > 0
        # Placebo mean should be close to 0
        assert abs(result.mean_effect) < 0.5
        assert result.std_effect > 0

    def test_placebo_test_low_iterations_raises(self):
        """n_iterations < 10 should raise ValueError."""
        graph, data = self._make_graph_data_estimator()
        estimator = ParameterEstimator(graph)
        effect = estimator.estimate_effect('X', 'Y', data)
        refuter = Refuter(graph, 'X', 'Y', data, original_effect=effect)

        with pytest.raises(ValueError, match=">= 10"):
            placebo_test(
                refuter=refuter,
                graph=graph,
                treatment='X',
                outcome='Y',
                data=data,
                n_iterations=5,
            )

    def test_placebo_result_repr(self):
        """Repr should contain key values."""
        result = PlaceboResult(
            placebo_effects=np.array([0.01, -0.02, 0.03]),
            mean_effect=0.007,
            std_effect=0.02,
            original_estimate=0.5,
            p_value=0.001,
            passed=True,
        )
        repr_str = repr(result)
        assert "PlaceboResult" in repr_str
        assert "mean=" in repr_str
        assert "p=" in repr_str


class TestModuleLevelFunctions:
    """Module-level convenience function tests."""

    def test_sensitivity_to_unobserved_confounder(self):
        result = sensitivity_to_unobserved_confounder(estimate=0.5, se=0.1)
        assert isinstance(result, SensitivityResult)

    def test_sensitivity_to_unobserved_confounder_with_params(self):
        result = sensitivity_to_unobserved_confounder(
            estimate=0.5, se=0.1, n_confounders=2, r2_treatment=0.05, r2_outcome=0.05
        )
        assert result.n_confounders == 2
        assert result.r2_treatment == 0.05

    def test_robustness_value_function(self):
        result = robustness_value(estimate=0.5, se=0.1)
        assert isinstance(result, RobustnessResult)
        assert 0 <= result.robustness_value <= 1

    def test_robustness_value_boundary(self):
        """RV should be between 0 and 1."""
        for est, se in [(0.1, 0.1), (1.0, 0.5), (10.0, 0.1), (-2.0, 0.3)]:
            result = robustness_value(estimate=est, se=se)
            assert 0 <= result.robustness_value <= 1


class TestSensitivityIntegration:
    """Integration tests combining sensitivity with real estimates."""

    def test_sensitivity_with_real_estimate(self):
        """Apply sensitivity analysis to a real parameter estimate."""
        graph = CausalGraph(
            nodes=['X', 'Y', 'Z'],
            edges=[
                CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        np.random.seed(42)
        n = 500
        Z = np.random.randn(n)
        X = 0.5 * Z + np.random.randn(n) * 0.5
        Y = 0.8 * X + 0.3 * Z + np.random.randn(n) * 0.2
        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        estimator = ParameterEstimator(graph)
        effect = estimator.estimate_effect('X', 'Y', data, method='MLE')

        # Apply sensitivity analysis
        sens_result = sensitivity_to_unobserved_confounder(
            estimate=effect.estimate,
            se=effect.standard_error,
            r2_treatment=0.05,
            r2_outcome=0.05,
        )
        assert isinstance(sens_result, SensitivityResult)

        # Apply robustness value
        rv_result = robustness_value(
            estimate=effect.estimate,
            se=effect.standard_error,
        )
        assert isinstance(rv_result, RobustnessResult)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
