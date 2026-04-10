"""Tests for SCM data generation and counterfactual sampling."""

import pytest
import numpy as np
import pandas as pd
from pycie.causal_reasoning import (
    CausalModel, CausalRelation, CausalRelationType,
)


class TestGenerateData:
    """Tests for CausalModel.generate_data()."""

    def test_generate_data_returns_dataframe(self):
        """Test that generate_data returns a pandas DataFrame."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        df = model.generate_data(n=50, seed=42)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 50

    def test_generate_data_columns(self):
        """Test that all variables appear as columns."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        df = model.generate_data(n=100, seed=0)
        assert "X" in df.columns
        assert "Y" in df.columns

    def test_generate_data_linear_relationship(self):
        """Test that generated data follows the structural equation on average."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 3.0 * c.get("X", 0)
        ))
        df = model.generate_data(n=10000, seed=42)
        # Y = 3*X + noise, so Y/X should be ~3 for large X
        mask = np.abs(df["X"]) > 1.0
        ratio = (df.loc[mask, "Y"] / df.loc[mask, "X"]).mean()
        assert abs(ratio - 3.0) < 0.2

    def test_generate_data_chain(self):
        """Test data generation on a chain X -> Y -> Z."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 0.5 * c.get("X", 0)
        ))
        model.add_causal_relation(CausalRelation(
            cause="Y", effect="Z",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 2.0 * c.get("Y", 0)
        ))
        df = model.generate_data(n=5000, seed=42)
        # Z = 2 * Y + noise = 2 * (0.5 * X + noise) + noise = X + noise
        corr_xz = np.corrcoef(df["X"], df["Z"])[0, 1]
        assert corr_xz > 0.3

    def test_generate_data_noise_std(self):
        """Test custom noise standard deviations."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: c.get("X", 0)
        ))
        df = model.generate_data(n=5000, noise_std={"Y": 0.01}, seed=42)
        # With very small noise, Y should be very close to X
        assert np.allclose(df["Y"], df["X"], atol=0.1)

    def test_generate_data_deterministic_seed(self):
        """Test that same seed produces same data."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: c.get("X", 0)
        ))
        df1 = model.generate_data(n=100, seed=42)
        df2 = model.generate_data(n=100, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_generate_data_no_equations_falls_back_to_noise(self):
        """Test that variables without structural equations get noise-only values."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_variable("Y")
        # No structural equation for Y
        df = model.generate_data(n=100, seed=42)
        assert "X" in df.columns
        assert "Y" in df.columns


class TestSampleCounterfactual:
    """Tests for CausalModel.sample_counterfactual()."""

    def test_returns_dataframe(self):
        """Test that sample_counterfactual returns a DataFrame."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        df = model.sample_counterfactual({"X": 5, "Y": 12}, n_samples=50, seed=42)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 50

    def test_counterfactual_columns(self):
        """Test that all variables appear as columns."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        df = model.sample_counterfactual({"X": 5, "Y": 12}, n_samples=10, seed=0)
        assert "X" in df.columns
        assert "Y" in df.columns

    def test_counterfactual_mean_near_factual(self):
        """Test that counterfactual Y values cluster around the factual-predicted value."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        # Factual: X=5, Y=12 => noise = 12 - 10 = 2
        # Counterfactual mean should be ~10 (the predicted value with X=5)
        df = model.sample_counterfactual({"X": 5, "Y": 12}, n_samples=5000, seed=42)
        # With X held at 5, predicted Y = 2*5 = 10, plus noise centered around 2
        # The noise_std used is |factual_noise| = 2, so mean should be ~10
        assert abs(df["Y"].mean() - 10.0) < 1.0

    def test_counterfactual_chain(self):
        """Test counterfactual sampling on chain X -> Y -> Z."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 0.5 * c.get("X", 0)
        ))
        model.add_causal_relation(CausalRelation(
            cause="Y", effect="Z",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 2.0 * c.get("Y", 0)
        ))
        df = model.sample_counterfactual(
            {"X": 10, "Y": 6, "Z": 14},
            n_samples=100,
            seed=42
        )
        assert "X" in df.columns
        assert "Y" in df.columns
        assert "Z" in df.columns

    def test_counterfactual_deterministic_seed(self):
        """Test that same seed produces same counterfactual samples."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        df1 = model.sample_counterfactual({"X": 5, "Y": 12}, n_samples=50, seed=42)
        df2 = model.sample_counterfactual({"X": 5, "Y": 12}, n_samples=50, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_counterfactual_no_equation(self):
        """Test counterfactual sampling when variable has no structural equation."""
        model = CausalModel("test")
        model.add_variable("X", is_exogenous=True)
        model.add_variable("Y")
        df = model.sample_counterfactual({"X": 5, "Y": 10}, n_samples=10, seed=0)
        # Y has no equation, so it should retain factual value
        assert (df["Y"] == 10).all()
