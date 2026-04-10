"""Tests for propensity score diagnostic tools."""

import numpy as np
import pandas as pd
import pytest

from pycie.causal_discovery.propensity_score import (
    assess_balance,
    assess_overlap,
    estimate_propensity_score,
    plot_love_plot,
)


@pytest.fixture
def sample_data():
    """Generate synthetic data with known confounding structure."""
    np.random.seed(42)
    n = 500

    # Confounders
    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(5, 2, n)
    x3 = np.random.binomial(1, 0.5, n)

    # Treatment depends on confounders (selection bias)
    logit = 0.5 * x1 + 0.3 * x2 - 0.4 * x3
    ps_true = 1 / (1 + np.exp(-logit))
    treatment = (np.random.random(n) < ps_true).astype(float)

    # Outcome depends on treatment and confounders
    outcome = 2 * treatment + 0.5 * x1 - 0.3 * x2 + np.random.normal(0, 1, n)

    data = pd.DataFrame({
        "treatment": treatment,
        "outcome": outcome,
        "x1": x1,
        "x2": x2,
        "x3": x3,
    })

    return data


@pytest.fixture
def estimated_ps(sample_data):
    """Estimated propensity scores from sample data."""
    return estimate_propensity_score(
        "treatment", ["x1", "x2", "x3"], sample_data
    )


class TestAssessBalance:
    def test_balance_returns_expected_keys(self, sample_data, estimated_ps):
        result = assess_balance(
            "treatment", ["x1", "x2", "x3"], estimated_ps, sample_data
        )
        assert "balance" in result
        assert "max_smd_unweighted" in result
        assert "max_smd_weighted" in result
        assert "n_imbalanced_pre" in result
        assert "n_imbalanced_post" in result
        assert "threshold" in result

    def test_balance_per_variable_keys(self, sample_data, estimated_ps):
        result = assess_balance(
            "treatment", ["x1", "x2", "x3"], estimated_ps, sample_data
        )
        for var in ["x1", "x2", "x3"]:
            assert var in result["balance"]
            entry = result["balance"][var]
            assert "smd_unweighted" in entry
            assert "smd_weighted" in entry
            assert "balanced" in entry

    def test_balance_smd_values_are_floats(self, sample_data, estimated_ps):
        result = assess_balance(
            "treatment", ["x1", "x2", "x3"], estimated_ps, sample_data
        )
        for var in ["x1", "x2", "x3"]:
            assert isinstance(result["balance"][var]["smd_unweighted"], float)
            assert isinstance(result["balance"][var]["smd_weighted"], float)
            assert isinstance(result["balance"][var]["balanced"], bool)

    def test_balance_threshold_affects_balanced_flag(self, sample_data, estimated_ps):
        # With a very high threshold, everything should be balanced
        result = assess_balance(
            "treatment", ["x1", "x2", "x3"], estimated_ps, sample_data,
            standardized_diff_threshold=10.0,
        )
        for var in ["x1", "x2", "x3"]:
            assert result["balance"][var]["balanced"] is True

    def test_balance_improved_after_weighting(self, sample_data, estimated_ps):
        """Weighting should generally reduce covariate imbalance."""
        result = assess_balance(
            "treatment", ["x1", "x2", "x3"], estimated_ps, sample_data
        )
        # At least one variable should show improvement
        improvements = [
            abs(result["balance"][v]["smd_weighted"])
            < abs(result["balance"][v]["smd_unweighted"])
            for v in ["x1", "x2", "x3"]
        ]
        assert any(improvements), (
            "At least one confounder should show improved balance after weighting"
        )

    def test_balance_counts(self, sample_data, estimated_ps):
        result = assess_balance(
            "treatment", ["x1", "x2", "x3"], estimated_ps, sample_data
        )
        assert isinstance(result["n_imbalanced_pre"], int)
        assert isinstance(result["n_imbalanced_post"], int)
        assert 0 <= result["n_imbalanced_pre"] <= 3
        assert 0 <= result["n_imbalanced_post"] <= 3

    def test_balance_constant_variable(self, sample_data, estimated_ps):
        """Constant variables should have SMD of 0."""
        data = sample_data.copy()
        data["constant"] = 1.0
        result = assess_balance(
            "treatment", ["constant"], estimated_ps, data
        )
        assert result["balance"]["constant"]["smd_unweighted"] == 0.0
        assert result["balance"]["constant"]["smd_weighted"] == 0.0
        assert result["balance"]["constant"]["balanced"] is True


class TestAssessOverlap:
    def test_overlap_returns_expected_keys(self, estimated_ps, sample_data):
        result = assess_overlap(estimated_ps, sample_data["treatment"].values)
        assert "bins" in result
        assert "n_violations" in result
        assert "prop_in_common_support" in result
        assert "warnings" in result

    def test_overlap_bins_structure(self, estimated_ps, sample_data):
        result = assess_overlap(
            estimated_ps, sample_data["treatment"].values, n_bins=10
        )
        assert len(result["bins"]) == 10
        for b in result["bins"]:
            assert "bin_low" in b
            assert "bin_high" in b
            assert "n_treated" in b
            assert "n_control" in b
            assert "prop_treated" in b
            assert "common_support" in b

    def test_overlap_n_bins_respected(self, estimated_ps, sample_data):
        for n_bins in [5, 10, 20]:
            result = assess_overlap(
                estimated_ps, sample_data["treatment"].values, n_bins=n_bins
            )
            assert len(result["bins"]) == n_bins

    def test_overlap_bin_edges_monotonic(self, estimated_ps, sample_data):
        result = assess_overlap(estimated_ps, sample_data["treatment"].values)
        bins = result["bins"]
        for i in range(len(bins) - 1):
            assert bins[i]["bin_low"] <= bins[i]["bin_high"]
            assert bins[i + 1]["bin_low"] == bins[i]["bin_high"]

    def test_overlap_total_counts_match(self, estimated_ps, sample_data):
        result = assess_overlap(estimated_ps, sample_data["treatment"].values)
        total_in_bins = sum(
            b["n_treated"] + b["n_control"] for b in result["bins"]
        )
        assert total_in_bins == len(sample_data)

    def test_overlap_violations_type(self, estimated_ps, sample_data):
        result = assess_overlap(estimated_ps, sample_data["treatment"].values)
        assert isinstance(result["n_violations"], int)
        assert isinstance(result["warnings"], list)
        assert result["n_violations"] == len(result["warnings"])

    def test_overlap_good_overlap_no_violations(self):
        """Perfectly overlapping PS should have no violations."""
        np.random.seed(42)
        ps = np.random.uniform(0.2, 0.8, 200)
        treatment = (np.random.random(200) < ps).astype(float)

        result = assess_overlap(ps, treatment, n_bins=5)
        assert result["n_violations"] == 0
        assert result["prop_in_common_support"] == 1.0

    def test_overlap_perfect_separation_violations(self):
        """Completely separated treatment should show violations."""
        np.random.seed(42)
        # Treated units have PS in [0.7, 0.9], control in [0.1, 0.3]
        ps = np.concatenate([
            np.random.uniform(0.7, 0.9, 100),
            np.random.uniform(0.1, 0.3, 100),
        ])
        treatment = np.concatenate([np.ones(100), np.zeros(100)])

        result = assess_overlap(ps, treatment, n_bins=10)
        # Some bins will have only treated or only control
        assert result["n_violations"] > 0
        assert result["prop_in_common_support"] < 1.0


class TestPlotLovePlot:
    def test_love_plot_returns_expected_keys(self, sample_data, estimated_ps):
        result = plot_love_plot(
            "treatment", estimated_ps, ["x1", "x2", "x3"], sample_data
        )
        assert "variables" in result
        assert "smd_unweighted" in result
        assert "smd_weighted" in result
        assert "threshold" in result
        assert "n_variables" in result

    def test_love_plot_variable_count(self, sample_data, estimated_ps):
        result = plot_love_plot(
            "treatment", estimated_ps, ["x1", "x2", "x3"], sample_data
        )
        assert result["n_variables"] == 3
        assert len(result["variables"]) == 3
        assert len(result["smd_unweighted"]) == 3
        assert len(result["smd_weighted"]) == 3

    def test_love_plot_values_match_balance(self, sample_data, estimated_ps):
        """Love plot SMDs should match assess_balance SMDs."""
        lp = plot_love_plot(
            "treatment", estimated_ps, ["x1", "x2"], sample_data
        )
        bal = assess_balance(
            "treatment", ["x1", "x2"], estimated_ps, sample_data
        )
        for i, var in enumerate(["x1", "x2"]):
            assert lp["smd_unweighted"][i] == pytest.approx(
                bal["balance"][var]["smd_unweighted"]
            )
            assert lp["smd_weighted"][i] == pytest.approx(
                bal["balance"][var]["smd_weighted"]
            )

    def test_love_plot_threshold_default(self, sample_data, estimated_ps):
        result = plot_love_plot(
            "treatment", estimated_ps, ["x1"], sample_data
        )
        assert result["threshold"] == 0.1
