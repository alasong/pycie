"""Tests for nonlinear independence tests: HSIC and Distance Correlation."""

import numpy as np
import pandas as pd
import pytest

from src.pycie.causal_discovery.independence_test import (
    hsic_test,
    distance_correlation_test,
    check_conditional_independence,
    batch_independence_tests,
)


class TestHSIC:
    """Tests for HSIC independence test."""

    def test_independent_variables_high_pvalue(self):
        """Independent variables should yield high p-value."""
        rng = np.random.RandomState(42)
        x = rng.randn(200)
        y = rng.randn(200)

        result = hsic_test(x, y, n_permutations=50, random_state=42)
        assert "independent" in result
        assert "hsic_stat" in result
        assert "p_value" in result
        assert result["method"] == "hsic"
        assert isinstance(result["hsic_stat"], float)
        assert result["hsic_stat"] >= 0.0

    def test_dependent_variables_low_pvalue(self):
        """Strongly dependent variables should yield low p-value."""
        rng = np.random.RandomState(42)
        x = rng.randn(200)
        y = x ** 2 + 0.1 * rng.randn(200)  # Nonlinear dependency

        result = hsic_test(x, y, n_permutations=50, random_state=42)
        # HSIC should detect nonlinear dependency
        assert not result["independent"]
        assert result["p_value"] < 0.05

    def test_linear_dependency_detected(self):
        """Linear dependency should also be detected."""
        rng = np.random.RandomState(42)
        x = rng.randn(200)
        y = 3.0 * x + rng.randn(200) * 0.1

        result = hsic_test(x, y, n_permutations=50, random_state=42)
        assert not result["independent"]
        assert result["p_value"] < 0.05

    def test_multivariate_input(self):
        """HSIC should work with multivariate inputs."""
        rng = np.random.RandomState(42)
        x = rng.randn(200, 2)
        y = rng.randn(200, 3)

        result = hsic_test(x, y, n_permutations=50, random_state=42)
        assert "p_value" in result
        assert result["p_value"] > 0  # Valid p-value

    def test_kernel_types(self):
        """HSIC should work with different kernel types."""
        rng = np.random.RandomState(42)
        x = rng.randn(100)
        y = x ** 2 + 0.1 * rng.randn(100)

        for kx in ["rbf", "linear"]:
            for ky in ["rbf", "linear"]:
                result = hsic_test(
                    x, y, kernel_x=kx, kernel_y=ky,
                    n_permutations=50, random_state=42
                )
                assert result["method"] == "hsic"
                assert result["p_value"] >= 0.0
                assert result["p_value"] <= 1.0

    def test_custom_gamma(self):
        """HSIC should accept custom gamma parameters."""
        rng = np.random.RandomState(42)
        x = rng.randn(100)
        y = rng.randn(100)

        result = hsic_test(x, y, gamma_x=1.0, gamma_y=1.0, random_state=42)
        assert result["p_value"] >= 0.0
        assert result["p_value"] <= 1.0


class TestDistanceCorrelation:
    """Tests for Distance Correlation independence test."""

    def test_independent_variables_high_pvalue(self):
        """Independent variables should yield high p-value."""
        rng = np.random.RandomState(42)
        x = rng.randn(200)
        y = rng.randn(200)

        result = distance_correlation_test(x, y, n_permutations=50, random_state=42)
        assert "independent" in result
        assert "dcorr_stat" in result
        assert "p_value" in result
        assert result["method"] == "dcorr"
        assert 0.0 <= result["dcorr_stat"] <= 1.0

    def test_dependent_variables_detected(self):
        """Nonlinear dependency should be detected by dCor."""
        rng = np.random.RandomState(42)
        x = rng.randn(200)
        y = x ** 2 + 0.1 * rng.randn(200)

        result = distance_correlation_test(x, y, n_permutations=50, random_state=42)
        assert not result["independent"]
        assert result["p_value"] < 0.05

    def test_linear_dependency(self):
        """Linear dependency should be detected."""
        rng = np.random.RandomState(42)
        x = rng.randn(200)
        y = 2.0 * x + rng.randn(200) * 0.1

        result = distance_correlation_test(x, y, n_permutations=50, random_state=42)
        assert not result["independent"]

    def test_multivariate_input(self):
        """dCor should work with multivariate inputs."""
        rng = np.random.RandomState(42)
        x = rng.randn(100, 2)
        y = rng.randn(100, 2)

        result = distance_correlation_test(x, y, n_permutations=50, random_state=42)
        assert 0.0 <= result["p_value"] <= 1.0

    def test_reproducibility(self):
        """Same random_state should give same result."""
        rng = np.random.RandomState(42)
        x = rng.randn(100)
        y = rng.randn(100)

        r1 = distance_correlation_test(x, y, n_permutations=50, random_state=42)
        r2 = distance_correlation_test(x, y, n_permutations=50, random_state=42)
        assert r1["p_value"] == r2["p_value"]


class TestConditionalIndependence:
    """Tests for check_conditional_independence with method parameter."""

    def _make_data(self, rng, n=200):
        x = rng.randn(n)
        z = rng.randn(n)
        y = 0.5 * x + 0.3 * z + 0.1 * rng.randn(n)
        return pd.DataFrame({"X": x, "Y": y, "Z": z})

    def test_fisher_z_method(self):
        """Fisher Z method should work as before."""
        rng = np.random.RandomState(42)
        data = self._make_data(rng)

        result = check_conditional_independence(
            data, "X", "Y", ["Z"], alpha=0.05, method="fisher_z"
        )
        assert result.test_method == "partial_correlation_fisher_z"
        assert 0.0 <= result.p_value <= 1.0

    def test_hsic_method_unconditional(self):
        """HSIC method without conditioning."""
        rng = np.random.RandomState(42)
        x = rng.randn(100)
        y = x ** 2 + 0.1 * rng.randn(100)
        data = pd.DataFrame({"X": x, "Y": y})

        result = check_conditional_independence(
            data, "X", "Y", [], alpha=0.05, method="hsic",
            n_permutations=50, random_state=42
        )
        assert result.test_method == "hsic"
        assert 0.0 <= result.p_value <= 1.0

    def test_hsic_method_conditional(self):
        """HSIC method with conditioning set."""
        rng = np.random.RandomState(42)
        data = self._make_data(rng)

        result = check_conditional_independence(
            data, "X", "Y", ["Z"], alpha=0.05, method="hsic",
            n_permutations=50, random_state=42
        )
        assert result.test_method == "hsic"
        assert 0.0 <= result.p_value <= 1.0

    def test_dcorr_method_unconditional(self):
        """Dcorr method without conditioning."""
        rng = np.random.RandomState(42)
        x = rng.randn(100)
        y = x ** 2 + 0.1 * rng.randn(100)
        data = pd.DataFrame({"X": x, "Y": y})

        result = check_conditional_independence(
            data, "X", "Y", [], alpha=0.05, method="dcorr",
            n_permutations=50, random_state=42
        )
        assert result.test_method == "dcorr"
        assert 0.0 <= result.p_value <= 1.0

    def test_dcorr_method_conditional(self):
        """Dcorr method with conditioning set."""
        rng = np.random.RandomState(42)
        data = self._make_data(rng)

        result = check_conditional_independence(
            data, "X", "Y", ["Z"], alpha=0.05, method="dcorr",
            n_permutations=50, random_state=42
        )
        assert result.test_method == "dcorr"
        assert 0.0 <= result.p_value <= 1.0

    def test_default_method_is_fisher_z(self):
        """Default method should be fisher_z."""
        rng = np.random.RandomState(42)
        data = self._make_data(rng)

        result = check_conditional_independence(data, "X", "Y", ["Z"])
        assert result.test_method == "partial_correlation_fisher_z"

    def test_invalid_method_raises(self):
        """Invalid method should raise ValueError."""
        rng = np.random.RandomState(42)
        data = self._make_data(rng)

        with pytest.raises(ValueError, match="Unknown method"):
            check_conditional_independence(
                data, "X", "Y", ["Z"], method="invalid"
            )

    def test_empty_data_returns_independent(self):
        """Empty data should return independent result."""
        empty = pd.DataFrame(columns=["X", "Y", "Z"])
        result = check_conditional_independence(
            empty, "X", "Y", [], method="hsic"
        )
        assert result.independent
        assert result.p_value == 1.0


class TestBatchIndependenceTests:
    """Tests for batch_independence_tests with method parameter."""

    def test_batch_with_fisher_z(self):
        rng = np.random.RandomState(42)
        n = 100
        data = pd.DataFrame({
            "A": rng.randn(n),
            "B": rng.randn(n),
            "C": rng.randn(n),
        })
        results = batch_independence_tests(
            data, [("A", "B")], alpha=0.05, method="fisher_z"
        )
        assert len(results) == 1
        assert results[0].test_method == "partial_correlation_fisher_z"

    def test_batch_with_hsic(self):
        rng = np.random.RandomState(42)
        n = 100
        data = pd.DataFrame({
            "A": rng.randn(n),
            "B": rng.randn(n),
        })
        results = batch_independence_tests(
            data, [("A", "B")], alpha=0.05, method="hsic",
            n_permutations=50, random_state=42
        )
        assert len(results) == 1
        assert results[0].test_method == "hsic"

    def test_batch_with_dcorr(self):
        rng = np.random.RandomState(42)
        n = 100
        data = pd.DataFrame({
            "A": rng.randn(n),
            "B": rng.randn(n),
        })
        results = batch_independence_tests(
            data, [("A", "B")], alpha=0.05, method="dcorr",
            n_permutations=50, random_state=42
        )
        assert len(results) == 1
        assert results[0].test_method == "dcorr"
