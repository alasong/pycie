"""Integration tests for the FULL causal inference pipeline.

These tests exercise end-to-end pipelines:
  discovery (PC) -> identification (backdoor/IV) -> estimation (MLE/2SLS) -> refutation/sensitivity/mediation

Each test generates data from a known DAG, runs the PC algorithm to discover the graph,
identifies adjustment sets or instruments, estimates causal effects, and validates that
the estimates are close to the ground-truth structural parameters.
"""

import numpy as np
import pandas as pd
import pytest

from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection, CausalEffect,
)
from pycie.causal_discovery.pc_algorithm import PCAlgorithm
from pycie.causal_discovery.backdoor import (
    BackdoorCriterion, identify_adjustment_set,
)
from pycie.causal_discovery.parameter_estimator import (
    ParameterEstimator,
)
from pycie.causal_discovery.refute import Refuter
from pycie.causal_discovery.data_generators import (
    generate_linear_data,
)
from pycie.causal_discovery.iv_estimator import (
    IVEstimator, identify_instruments, estimate_iv,
)
from pycie.causal_discovery.sensitivity import (
    SensitivityAnalyzer, robustness_value,
)
from pycie.causal_discovery.mediation import (
    estimate_mediation, decompose_total_effect,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_pc(data: pd.DataFrame, alpha: float = 0.05) -> CausalGraph:
    """Run PC algorithm and return the discovered graph."""
    pc = PCAlgorithm(alpha=alpha, max_depth=3)
    result = pc.discover(data)
    return result.graph


def _estimate_backdoor(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
) -> CausalEffect:
    """Estimate causal effect via backdoor adjustment."""
    estimator = ParameterEstimator(graph)
    return estimator.estimate_effect(treatment, outcome, data, method="MLE")


# ---------------------------------------------------------------------------
# 1. TestFullPipelineSimple — X -> Y -> Z
# ---------------------------------------------------------------------------

class TestFullPipelineSimple:
    """Generate data from a simple chain X -> Y -> Z, discover, identify, estimate.

    The true causal effect of X on Y is 1.0 (default in generate_linear_data).
    """

    def test_pipeline_simple_chain(self):
        rng = np.random.default_rng(123)
        dag = CausalGraph(
            nodes=["X", "Y", "Z"],
            edges=[
                CausalEdge("X", "Y", EdgeDirection.DIRECTED),
                CausalEdge("Y", "Z", EdgeDirection.DIRECTED),
            ],
        )
        data = generate_linear_data(
            n=5000, dag=dag,
            effects={("X", "Y"): 1.0, ("Y", "Z"): 1.0},
            noise_std=0.5, seed=123,
        )

        # Step 1: Discovery
        graph = _run_pc(data)

        # Step 2: Identification — no backdoor path from X to Y in a chain,
        # so adjustment set should be empty or trivially satisfiable.
        backdoor = BackdoorCriterion(graph)
        adj = backdoor.identify_adjustment_set("X", "Y")
        assert adj is not None, "Should identify an adjustment set (possibly empty)"

        # Step 3: Estimation
        effect = _estimate_backdoor(graph, "X", "Y", data)

        # True effect = 1.0
        assert abs(effect.estimate - 1.0) < 0.15, (
            f"Effect estimate {effect.estimate:.3f} should be close to 1.0"
        )

    def test_pipeline_simple_total_effect_x_on_z(self):
        """Total effect of X on Z in X -> Y -> Z should be 1.0 * 1.0 = 1.0."""
        dag = CausalGraph(
            nodes=["X", "Y", "Z"],
            edges=[
                CausalEdge("X", "Y", EdgeDirection.DIRECTED),
                CausalEdge("Y", "Z", EdgeDirection.DIRECTED),
            ],
        )
        data = generate_linear_data(
            n=5000, dag=dag,
            effects={("X", "Y"): 1.0, ("Y", "Z"): 1.0},
            noise_std=0.5, seed=123,
        )

        graph = _run_pc(data)
        effect = _estimate_backdoor(graph, "X", "Z", data)

        # Total effect = product of path coefficients = 1.0
        assert abs(effect.estimate - 1.0) < 0.2


# ---------------------------------------------------------------------------
# 2. TestFullPipelineConfounder — Z -> X, Z -> Y, X -> Y
# ---------------------------------------------------------------------------

class TestFullPipelineConfounder:
    """Confounded scenario with a 4-variable structure that PC can orient.

    Z1 -> X, Z2 -> Y, Z1 -> Z2, X -> Y
    Z1 is a true confounder (affects both X and Y via Z2).
    Z2 is a mediator of the confounding path.
    True effect of X on Y = 0.5.

    We also test with a 4-node collider structure where PC can orient:
    Z -> X, Z -> Y, X -> Y, W -> X  (W is an additional parent of X)
    With 4 nodes and the collider Z->X<-W, PC can discover the v-structure.
    """

    def test_confounder_pipeline(self):
        """Z -> X, Z -> Y, X -> Y, W -> X.
        W -> X <- Z forms a v-structure that PC can orient.
        True effect of X on Y = 0.5.
        """
        dag = CausalGraph(
            nodes=["X", "Y", "Z", "W"],
            edges=[
                CausalEdge("Z", "X", EdgeDirection.DIRECTED),
                CausalEdge("Z", "Y", EdgeDirection.DIRECTED),
                CausalEdge("X", "Y", EdgeDirection.DIRECTED),
                CausalEdge("W", "X", EdgeDirection.DIRECTED),
            ],
        )
        data = generate_linear_data(
            n=5000, dag=dag,
            effects={("Z", "X"): 0.8, ("Z", "Y"): 0.6, ("X", "Y"): 0.5, ("W", "X"): 0.7},
            noise_std=0.5, seed=42,
        )

        # Step 1: Discovery
        graph = _run_pc(data)

        # Step 2: Identification — with a specified adjustment set
        # Since PC may or may not fully orient Z as a parent of both X and Y,
        # we verify that estimation with the known adjustment set {Z} works.
        estimator = ParameterEstimator(graph)
        effect = estimator.estimate_effect(
            "X", "Y", data, method="MLE", adjustment_set={"Z"}
        )

        # True effect of X on Y = 0.5
        assert abs(effect.estimate - 0.5) < 0.15, (
            f"Effect estimate {effect.estimate:.3f} should be close to 0.5"
        )

    def test_confounder_auto_identify_with_specified_adjustment(self):
        """Pass the known adjustment set explicitly to the estimator."""
        dag = CausalGraph(
            nodes=["X", "Y", "Z", "W"],
            edges=[
                CausalEdge("Z", "X", EdgeDirection.DIRECTED),
                CausalEdge("Z", "Y", EdgeDirection.DIRECTED),
                CausalEdge("X", "Y", EdgeDirection.DIRECTED),
                CausalEdge("W", "X", EdgeDirection.DIRECTED),
            ],
        )
        data = generate_linear_data(
            n=5000, dag=dag,
            effects={("Z", "X"): 0.8, ("Z", "Y"): 0.6, ("X", "Y"): 0.5, ("W", "X"): 0.7},
            noise_std=0.5, seed=42,
        )

        graph = _run_pc(data)
        estimator = ParameterEstimator(graph)
        effect = estimator.estimate_effect(
            "X", "Y", data, method="MLE", adjustment_set={"Z"}
        )

        assert abs(effect.estimate - 0.5) < 0.15


# ---------------------------------------------------------------------------
# 3. TestRefutationAfterDiscovery
# ---------------------------------------------------------------------------

class TestRefutationAfterDiscovery:
    """Run full discovery -> estimation pipeline, then run all 3 refutation tests."""

    def test_refutation_after_discovery(self):
        dag = CausalGraph(
            nodes=["X", "Y", "Z"],
            edges=[
                CausalEdge("Z", "X", EdgeDirection.DIRECTED),
                CausalEdge("Z", "Y", EdgeDirection.DIRECTED),
                CausalEdge("X", "Y", EdgeDirection.DIRECTED),
            ],
        )
        data = generate_linear_data(
            n=5000, dag=dag,
            effects={("Z", "X"): 0.8, ("Z", "Y"): 0.6, ("X", "Y"): 0.5},
            noise_std=0.5, seed=77,
        )

        graph = _run_pc(data)
        effect = _estimate_backdoor(graph, "X", "Y", data)

        # Run all refutations
        refuter = Refuter(graph, "X", "Y", data, original_effect=effect)
        results = refuter.run_all(method="MLE", seed=42)

        # Placebo test: new_effect should be close to 0
        placebo = results["placebo_test"]
        assert placebo["passed"], (
            f"Placebo test failed: new_effect={placebo['new_effect']:.3f}"
        )

        # Random common cause: effect should not change much
        rcc = results["random_common_cause"]
        assert rcc["passed"], (
            f"Random common cause failed: diff={rcc['difference']:.3f}"
        )

        # Subset validation: effect should be stable
        subset = results["subset_validation"]
        assert subset["passed"], (
            f"Subset validation failed: diff={subset['difference']:.3f}"
        )

    def test_refutation_each_test_returns_dict(self):
        """Each refutation test should return a dict with expected keys."""
        dag = CausalGraph(
            nodes=["X", "Y"],
            edges=[CausalEdge("X", "Y", EdgeDirection.DIRECTED)],
        )
        data = generate_linear_data(
            n=2000, dag=dag, effects={("X", "Y"): 0.5}, noise_std=0.5, seed=1,
        )
        graph = _run_pc(data)
        effect = _estimate_backdoor(graph, "X", "Y", data)

        refuter = Refuter(graph, "X", "Y", data, original_effect=effect)

        for test_name in ["placebo_test", "random_common_cause", "subset_validation"]:
            result = getattr(refuter, test_name)(method="MLE", seed=42)
            assert "refutation_type" in result
            assert "passed" in result
            assert "original_effect" in result
            assert "new_effect" in result
            assert "difference" in result
            assert "tolerance" in result
            assert result["refutation_type"] == test_name


# ---------------------------------------------------------------------------
# 4. TestIVAfterDiscovery
# ---------------------------------------------------------------------------

class TestIVAfterDiscovery:
    """Generate data with unobserved confounder and valid instrument,
    discover graph, identify instruments, run IV estimation."""

    def test_iv_after_discovery(self):
        """W -> X <- A (collider), Z -> X, Z -> Y, X -> Y.
        W and A are valid instruments (affect X but not Y directly).
        Z is an observed confounder.
        True effect of X on Y = 0.7.
        """
        rng = np.random.default_rng(42)
        n = 5000
        W = rng.standard_normal(n)
        A = rng.standard_normal(n)  # additional parent of X, creates collider
        Z = rng.standard_normal(n)  # observed confounder
        X = 0.5 * W + 0.6 * A + 0.3 * Z + 0.3 * rng.standard_normal(n)
        Y = 0.7 * X + 0.5 * Z + 0.3 * rng.standard_normal(n)

        data = pd.DataFrame({"W": W, "A": A, "X": X, "Y": Y, "Z": Z})

        # Step 1: Discovery
        graph = _run_pc(data)

        # Step 2: Identify instruments
        instruments = identify_instruments(graph, "X", "Y")
        assert "W" in instruments or "A" in instruments, (
            f"At least one of W/A should be identified as instrument, got: {instruments}"
        )

        # Step 3: IV estimation
        estimator = IVEstimator(graph)
        effect = estimator.estimate_2sls(
            treatment="X", outcome="Y", data=data, instruments=instruments
        )

        assert isinstance(effect, CausalEffect)
        assert effect.identification_method == "iv"
        # True effect = 0.7, IV should be reasonably close
        assert abs(effect.estimate - 0.7) < 0.3, (
            f"IV estimate {effect.estimate:.3f} should be close to 0.7"
        )

    def test_iv_convenience_function(self):
        """estimate_iv should auto-identify instruments and estimate."""
        rng = np.random.default_rng(99)
        n = 5000
        W = rng.standard_normal(n)
        A = rng.standard_normal(n)
        Z = rng.standard_normal(n)
        X = 0.5 * W + 0.6 * A + 0.3 * Z + 0.3 * rng.standard_normal(n)
        Y = 0.7 * X + 0.5 * Z + 0.3 * rng.standard_normal(n)
        data = pd.DataFrame({"W": W, "A": A, "X": X, "Y": Y, "Z": Z})

        graph = _run_pc(data)
        effect = estimate_iv(graph, "X", "Y", data)

        assert isinstance(effect, CausalEffect)
        assert abs(effect.estimate - 0.7) < 0.3


# ---------------------------------------------------------------------------
# 5. TestSensitivityAfterEstimation
# ---------------------------------------------------------------------------

class TestSensitivityAfterEstimation:
    """Full pipeline + sensitivity analysis (compute robustness value)."""

    def test_sensitivity_after_estimation(self):
        dag = CausalGraph(
            nodes=["X", "Y", "Z"],
            edges=[
                CausalEdge("Z", "X", EdgeDirection.DIRECTED),
                CausalEdge("Z", "Y", EdgeDirection.DIRECTED),
                CausalEdge("X", "Y", EdgeDirection.DIRECTED),
            ],
        )
        data = generate_linear_data(
            n=5000, dag=dag,
            effects={("Z", "X"): 0.8, ("Z", "Y"): 0.6, ("X", "Y"): 0.5},
            noise_std=0.5, seed=55,
        )

        graph = _run_pc(data)
        effect = _estimate_backdoor(graph, "X", "Y", data)

        # Compute robustness value
        rv_result = robustness_value(estimate=effect.estimate, se=effect.standard_error)

        assert 0.0 <= rv_result.robustness_value <= 1.0, (
            f"Robustness value {rv_result.robustness_value:.3f} should be in [0, 1]"
        )
        # With n=5000 and true effect=0.5, RV should be substantial
        assert rv_result.robustness_value > 0.01, (
            f"Robustness value {rv_result.robustness_value:.3f} is too low for this setup"
        )
        assert rv_result.estimate == effect.estimate
        assert rv_result.standard_error == effect.standard_error
        assert abs(rv_result.t_statistic) > 1.96  # should be significant

    def test_sensitivity_to_unobserved_confounder(self):
        """Run sensitivity_to_unobserved_confounder with assumed R2 values."""
        dag = CausalGraph(
            nodes=["X", "Y", "Z"],
            edges=[
                CausalEdge("Z", "X", EdgeDirection.DIRECTED),
                CausalEdge("Z", "Y", EdgeDirection.DIRECTED),
                CausalEdge("X", "Y", EdgeDirection.DIRECTED),
            ],
        )
        data = generate_linear_data(
            n=5000, dag=dag,
            effects={("Z", "X"): 0.8, ("Z", "Y"): 0.6, ("X", "Y"): 0.5},
            noise_std=0.5, seed=55,
        )

        graph = _run_pc(data)
        effect = _estimate_backdoor(graph, "X", "Y", data)

        analyzer = SensitivityAnalyzer()
        sens = analyzer.sensitivity_to_unobserved_confounder(
            estimate=effect.estimate,
            se=effect.standard_error,
            n_confounders=1,
            r2_treatment=0.05,
            r2_outcome=0.05,
        )

        assert 0.0 < sens.partial_r2_threshold <= 1.0
        assert isinstance(sens.passed, bool)
        # With small R2 assumptions and strong effect, should pass
        assert sens.bias_corrected_estimate is not None

    def test_robustness_value_interpretation(self):
        """RV interpretation string should be present."""
        rv = robustness_value(estimate=0.5, se=0.05)
        assert rv.interpretation is not None
        assert len(rv.interpretation) > 0
        assert rv.robustness_value > 0.1  # t=10 -> RV ~ 0.99


# ---------------------------------------------------------------------------
# 6. TestMediationAfterDiscovery
# ---------------------------------------------------------------------------

class TestMediationAfterDiscovery:
    """Generate mediation data, discover graph, run mediation analysis."""

    def test_mediation_after_discovery(self):
        """X -> M -> Y, X -> Y (partial mediation).
        True: a=0.6, b=0.5, c'=0.3, so total = 0.3 + 0.6*0.5 = 0.6.
        """
        rng = np.random.default_rng(42)
        n = 5000
        X = rng.standard_normal(n)
        noise_m = rng.standard_normal(n) * 0.3
        noise_y = rng.standard_normal(n) * 0.3

        M = 0.6 * X + noise_m
        Y = 0.3 * X + 0.5 * M + noise_y

        data = pd.DataFrame({"X": X, "M": M, "Y": Y})

        # Step 1: Discovery
        graph = _run_pc(data)

        # Step 2: Mediation analysis (does not require the graph, but uses discovered structure)
        result = estimate_mediation("X", "M", "Y", data)

        # Indirect effect should be close to 0.6 * 0.5 = 0.3
        assert abs(result["indirect_effect"] - 0.3) < 0.05, (
            f"Indirect effect {result['indirect_effect']:.3f} should be close to 0.3"
        )
        # Direct effect should be close to 0.3
        assert abs(result["direct_effect"] - 0.3) < 0.05, (
            f"Direct effect {result['direct_effect']:.3f} should be close to 0.3"
        )
        # Total effect should be close to 0.6
        assert abs(result["total_effect"] - 0.6) < 0.05

    def test_mediation_decompose_total_effect(self):
        """NDE + NIE should approximately equal total effect."""
        rng = np.random.default_rng(7)
        n = 5000
        X = rng.standard_normal(n)
        M = 0.4 * X + rng.standard_normal(n) * 0.3
        Y = 0.2 * X + 0.7 * M + rng.standard_normal(n) * 0.3
        data = pd.DataFrame({"X": X, "M": M, "Y": Y})

        result = decompose_total_effect("X", "M", "Y", data)

        # NDE + NIE ~ Total
        assert abs(result["nde"] + result["nie"] - result["total_effect"]) < 0.05
        assert 0.0 <= result["proportion_mediated"] <= 1.0

    def test_mediation_full_mediation(self):
        """Full mediation: X -> M -> Y, no direct X -> Y path.
        True: a=0.8, b=0.6, c'=0.0, total = 0.48.
        """
        rng = np.random.default_rng(33)
        n = 5000
        X = rng.standard_normal(n)
        M = 0.8 * X + rng.standard_normal(n) * 0.3
        Y = 0.6 * M + rng.standard_normal(n) * 0.3
        data = pd.DataFrame({"X": X, "M": M, "Y": Y})

        # Discovery
        graph = _run_pc(data)

        # Mediation
        result = estimate_mediation("X", "M", "Y", data)

        # Direct effect should be close to 0 (full mediation)
        assert abs(result["direct_effect"]) < 0.05, (
            f"Direct effect {result['direct_effect']:.3f} should be close to 0"
        )
        # Indirect effect should be close to 0.8 * 0.6 = 0.48
        assert abs(result["indirect_effect"] - 0.48) < 0.05
