"""Mediation Analysis unit tests.

Tests for estimate_mediation, decompose_total_effect, and convenience functions.
"""

import numpy as np
import pandas as pd
import pytest

from pycie.causal_discovery.mediation import (
    decompose_total_effect,
    estimate_mediation,
    mediation_analysis,
)


def _make_mediation_data(
    true_a=0.6,
    true_b=0.5,
    true_c=0.3,
    confound_effect=0.0,
    n=2000,
    rng=None,
):
    """Generate data from a known mediation model.

    If confound_effect > 0, a confounder Z affects both M and Y:
        Z ~ N(0,1)
        T ~ N(0,1)
        M = true_a * T + confound_effect * Z + noise
        Y = true_c * T + true_b * M + confound_effect * Z + noise

    The indirect effect = true_a * true_b
    The direct effect = true_c
    The total effect = true_c + true_a * true_b
    """
    if rng is None:
        rng = np.random.default_rng(42)

    Z = rng.standard_normal(n) if confound_effect > 0 else np.zeros(n)
    T = rng.standard_normal(n)
    noise_m = rng.standard_normal(n) * 0.3
    noise_y = rng.standard_normal(n) * 0.3

    M = true_a * T + confound_effect * Z + noise_m
    Y = true_c * T + true_b * M + confound_effect * Z + noise_y

    if confound_effect > 0:
        return pd.DataFrame({"T": T, "M": M, "Y": Y, "Z": Z})
    return pd.DataFrame({"T": T, "M": M, "Y": Y})


class TestEstimateMediation:
    """Tests for estimate_mediation."""

    def test_basic_mediation_no_confounders(self):
        """Estimates should be close to true values without confounders."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(true_a=0.6, true_b=0.5, true_c=0.3, n=2000, rng=rng)

        result = estimate_mediation("T", "M", "Y", data)

        # Direct effect should be ~0.3
        assert abs(result["direct_effect"] - 0.3) < 0.05
        # Indirect effect should be ~0.6 * 0.5 = 0.3
        assert abs(result["indirect_effect"] - 0.3) < 0.05
        # Total effect should be ~0.3 + 0.3 = 0.6
        assert abs(result["total_effect"] - 0.6) < 0.05

    def test_mediation_with_confounders(self):
        """Mediation with confounders should adjust correctly."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(
            true_a=0.6, true_b=0.5, true_c=0.3, confound_effect=0.4, n=2000, rng=rng
        )

        result = estimate_mediation("T", "M", "Y", data, confounders={"Z"})

        # With confounder adjustment, direct effect ~0.3
        assert abs(result["direct_effect"] - 0.3) < 0.05
        # Indirect effect ~0.3
        assert abs(result["indirect_effect"] - 0.3) < 0.05

    def test_confidence_intervals(self):
        """Confidence intervals should contain point estimates."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(n=1000, rng=rng)
        result = estimate_mediation("T", "M", "Y", data)

        # Total effect CI
        ci_low, ci_high = result["total_effect_ci"]
        assert ci_low < result["total_effect"] < ci_high

        # Direct effect CI
        ci_low, ci_high = result["direct_effect_ci"]
        assert ci_low < result["direct_effect"] < ci_high

        # Indirect effect CI
        ci_low, ci_high = result["indirect_effect_ci"]
        assert ci_low < result["indirect_effect"] < ci_high

    def test_proportion_mediated(self):
        """Proportion mediated should be indirect / total."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(true_a=0.6, true_b=0.5, true_c=0.3, n=5000, rng=rng)
        result = estimate_mediation("T", "M", "Y", data)

        expected_prop = result["indirect_effect"] / result["total_effect"]
        assert abs(result["proportion_mediated"] - expected_prop) < 1e-6

    def test_proportion_mediated_near_zero_total(self):
        """When total effect ~0, proportion_mediated should be very large (or NaN)."""
        rng = np.random.default_rng(42)
        # Set direct = -indirect so total ~0: true_c = -(true_a * true_b) = -0.3
        data = _make_mediation_data(true_a=0.6, true_b=0.5, true_c=-0.3, n=5000, rng=rng)
        result = estimate_mediation("T", "M", "Y", data)

        # With total effect near zero, proportion_mediated should be either NaN
        # or have a very large absolute value (> 5, since indirect ~ 0.3 and total ~ 0)
        if np.isnan(result["proportion_mediated"]):
            assert True  # expected NaN path
        else:
            # Total effect is tiny but nonzero -> proportion is huge
            assert abs(result["proportion_mediated"]) > 5
            assert abs(result["total_effect"]) < 0.05

    def test_path_a_and_path_b(self):
        """Path coefficients should match true values."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(true_a=0.8, true_b=0.4, n=5000, rng=rng)
        result = estimate_mediation("T", "M", "Y", data)

        assert abs(result["path_a"] - 0.8) < 0.03
        assert abs(result["path_b"] - 0.4) < 0.03

    def test_missing_column_raises(self):
        """Missing columns should raise ValueError."""
        data = pd.DataFrame({"T": [1, 2, 3], "Y": [4, 5, 6]})
        with pytest.raises(ValueError, match="Missing columns"):
            estimate_mediation("T", "M", "Y", data)

    def test_empty_data_raises(self):
        """Empty data should raise ValueError."""
        data = pd.DataFrame(columns=["T", "M", "Y"])
        with pytest.raises(ValueError, match="empty"):
            estimate_mediation("T", "M", "Y", data)

    def test_sample_size(self):
        """Sample size should match data length."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(n=750, rng=rng)
        result = estimate_mediation("T", "M", "Y", data)
        assert result["n"] == 750

    def test_standard_errors_positive(self):
        """Standard errors should be non-negative."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(n=500, rng=rng)
        result = estimate_mediation("T", "M", "Y", data)

        assert result["path_a_se"] >= 0
        assert result["path_b_se"] >= 0
        assert result["total_effect_se"] >= 0
        assert result["direct_effect_se"] >= 0
        assert result["indirect_effect_se"] >= 0

    def test_large_effect(self):
        """Should handle large effects."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(true_a=2.0, true_b=1.5, true_c=1.0, n=2000, rng=rng)
        result = estimate_mediation("T", "M", "Y", data)

        # Indirect = 2.0 * 1.5 = 3.0
        assert abs(result["indirect_effect"] - 3.0) < 0.2
        # Direct = 1.0
        assert abs(result["direct_effect"] - 1.0) < 0.1

    def test_negative_effect(self):
        """Should handle negative mediation effects."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(true_a=-0.5, true_b=0.6, true_c=0.2, n=2000, rng=rng)
        result = estimate_mediation("T", "M", "Y", data)

        # Indirect = -0.5 * 0.6 = -0.3
        assert result["indirect_effect"] < 0
        assert abs(result["indirect_effect"] - (-0.3)) < 0.05


class TestDecomposeTotalEffect:
    """Tests for decompose_total_effect convenience function."""

    def test_decomposition_adds_up(self):
        """NDE + NIE should approximately equal total effect."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(n=3000, rng=rng)
        result = decompose_total_effect("T", "M", "Y", data)

        # Total = NDE + NIE (within tolerance due to different model specs)
        decomposition_sum = result["nde"] + result["nie"]
        assert abs(decomposition_sum - result["total_effect"]) < 0.05

    def test_returns_expected_keys(self):
        """Result should have the four core keys."""
        rng = np.random.default_rng(42)
        data = _make_mediation_data(n=500, rng=rng)
        result = decompose_total_effect("T", "M", "Y", data)

        assert "total_effect" in result
        assert "nde" in result
        assert "nie" in result
        assert "proportion_mediated" in result


class TestMediationAnalysisAlias:
    """Tests for the mediation_analysis convenience alias."""

    def test_alias_is_same_function(self):
        """mediation_analysis should be the same as estimate_mediation."""
        assert mediation_analysis is estimate_mediation

    def test_alias_works(self):
        rng = np.random.default_rng(42)
        data = _make_mediation_data(n=500, rng=rng)
        result = mediation_analysis("T", "M", "Y", data)
        assert "total_effect" in result
