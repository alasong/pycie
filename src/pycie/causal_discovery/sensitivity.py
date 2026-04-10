"""Sensitivity Analysis for Unobserved Confounding.

Implements sensitivity analysis methods for assessing how robust causal effect
estimates are to potential unobserved confounders.

Methods implemented:
- **Sensitivity to Unobserved Confounder**: Linear sensitivity analysis measuring
  how strong an unobserved confounder would need to be to explain away the effect.
  Inspired by DoWhy's sensitivity analysis and the E-value framework.

- **Robustness Value** (Cinelli & Hazlett 2020): The minimum partial R-squared of
  an unobserved confounder with both treatment and outcome that would reduce the
  estimate to statistical significance (i.e., make the confidence interval include zero).

- **Placebo Test Runner**: Runs placebo tests by estimating the effect of treatment
  on pseudo-outcomes (or placebo treatments on real outcomes). The distribution of
  placebo effects should center around zero if the estimator is valid.

References:
- Cinelli, C. & Hazlett, C. (2020). "Making Sense of Sensitivity: Extending Omitted
  Variable Bias." Journal of the Royal Statistical Society, Series B.
- Ding, P. & VanderWeele, T.J. (2016). "Sensitivity Analysis without Assumptions."
  Epidemiology, 27(3), 368-377.
- VanderWeele, T.J. & Ding, P. (2017). "Sensitivity Analysis in Observational Research:
  Introducing the E-Value." Annals of Internal Medicine, 167(4), 268-274.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Set, TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats

if TYPE_CHECKING:
    from .types import CausalGraph, CausalEffect
    from .refute import Refuter
from .parameter_estimator import ParameterEstimator
from .backdoor import BackdoorCriterion
from .types import CausalGraph, CausalEdge, EdgeDirection

logger = logging.getLogger(__name__)


@dataclass
class SensitivityResult:
    """Result of sensitivity analysis to unobserved confounding.

    Attributes:
        original_estimate: The original causal effect estimate.
        bias_corrected_estimate: The estimate after accounting for confounder bias.
        confounding_risk_ratio: Ratio quantifying how much bias would nullify the effect.
        partial_r2_threshold: The partial R-squared value at which the effect becomes zero.
        n_confounders: Number of hypothetical confounders assumed.
        r2_treatment: Assumed R-squared of confounder(s) with treatment.
        r2_outcome: Assumed R-squared of confounder(s) with outcome.
        passed: Whether the estimate remains non-zero under the assumed confounding.
    """

    original_estimate: float
    bias_corrected_estimate: float
    confounding_risk_ratio: float
    partial_r2_threshold: float
    n_confounders: int
    r2_treatment: float
    r2_outcome: float
    passed: bool

    def __repr__(self) -> str:
        return (
            f"SensitivityResult(original={self.original_estimate:.3f}, "
            f"bias_corrected={self.bias_corrected_estimate:.3f}, "
            f"partial_R2_threshold={self.partial_r2_threshold:.3f}, "
            f"passed={self.passed})"
        )


@dataclass
class RobustnessResult:
    """Result of robustness value computation.

    Attributes:
        robustness_value: Minimum partial R-squared of a confounder with both
            treatment and outcome that would reduce the estimate to zero.
            Values closer to 1 indicate high robustness; values closer to 0
            indicate fragility.
        estimate: The original point estimate.
        standard_error: The standard error of the estimate.
        t_statistic: The t-statistic of the estimate.
        interpretation: Human-readable interpretation of the RV.
    """

    robustness_value: float
    estimate: float
    standard_error: float
    t_statistic: float
    interpretation: str

    def __repr__(self) -> str:
        return (
            f"RobustnessResult(RV={self.robustness_value:.3f}, "
            f"t={self.t_statistic:.3f})"
        )


@dataclass
class PlaceboResult:
    """Result of placebo test.

    Attributes:
        placebo_effects: Array of estimated effects from placebo tests.
        mean_effect: Mean of the placebo effect distribution.
        std_effect: Standard deviation of the placebo effect distribution.
        original_estimate: The original causal effect estimate.
        p_value: P-value testing whether the original estimate is an outlier
            from the placebo distribution.
        passed: Whether the original estimate is significantly different from
            the placebo distribution.
    """

    placebo_effects: np.ndarray
    mean_effect: float
    std_effect: float
    original_estimate: float
    p_value: float
    passed: bool

    def __repr__(self) -> str:
        return (
            f"PlaceboResult(mean={self.mean_effect:.4f}, "
            f"std={self.std_effect:.4f}, "
            f"original={self.original_estimate:.3f}, "
            f"p={self.p_value:.4f}, passed={self.passed})"
        )


class SensitivityAnalyzer:
    """Sensitivity analysis for causal effect estimates.

    Assesses how robust a causal effect estimate is to potential
    unobserved confounding, following the framework of Cinelli & Hazlett (2020)
    and related methods.

    Example:
        >>> analyzer = SensitivityAnalyzer()
        >>> result = analyzer.sensitivity_to_unobserved_confounder(
        ...     estimate=0.5, se=0.1, r2_treatment=0.05, r2_outcome=0.05
        ... )
        >>> print(result)
    """

    def sensitivity_to_unobserved_confounder(
        self,
        estimate: float,
        se: float,
        n_confounders: int = 1,
        r2_treatment: float = 0.1,
        r2_outcome: float = 0.1,
    ) -> SensitivityResult:
        """Linear sensitivity analysis for unobserved confounding.

        Computes how strong an unobserved confounder would need to be to
        explain away the estimated causal effect. This follows the approach
        where the bias from an unobserved confounder is bounded by:

            bias <= sqrt(R2_treatment * R2_outcome) / (1 - R2_treatment) * |estimate|

        For multiple confounders, the bounds scale with n_confounders.

        Args:
            estimate: The original causal effect point estimate.
            se: The standard error of the estimate.
            n_confounders: Number of hypothetical unobserved confounders.
            r2_treatment: Partial R-squared of the confounder(s) with the treatment.
            r2_outcome: Partial R-squared of the confounder(s) with the outcome.

        Returns:
            SensitivityResult with bias-corrected estimate and thresholds.
        """
        if se <= 0:
            raise ValueError("Standard error must be positive")
        if n_confounders < 1:
            raise ValueError("n_confounders must be >= 1")
        if not (0 <= r2_treatment < 1):
            raise ValueError("r2_treatment must be in [0, 1)")
        if not (0 <= r2_outcome < 1):
            raise ValueError("r2_outcome must be in [0, 1)")

        # Bound on the confounding bias (Cinelli & Hazlett 2020)
        # The maximum bias from one unobserved confounder is:
        #   bias_max = sqrt(r2_treatment * r2_outcome / (1 - r2_treatment) / (1 - r2_outcome)) * se_scale
        # We use a simplified linear bound:
        #   bias <= sqrt(r2_treatment * r2_outcome) * |estimate| / (1 - r2_treatment)
        confounding_strength = np.sqrt(r2_treatment * r2_outcome) / (1 - r2_treatment)

        # Scale for multiple confounders
        total_bias = confounding_strength * n_confounders * abs(estimate)

        # Bias-corrected estimate
        bias_sign = np.sign(estimate)
        bias_corrected = estimate - bias_sign * total_bias

        # Confounding Risk Ratio: how much bias relative to the SE
        crr = total_bias / se

        # Partial R-squared threshold: what R2 would nullify the effect?
        # Solve: estimate * sqrt(r2 * r2) / (1 - r2) * n = |estimate|
        # => sqrt(r2^2) / (1 - r2) = 1/n
        # => r2 / (1 - r2) = 1/n
        # => r2 = 1 / (n + 1)
        # More precisely: the R2 at which bias_corrected = 0
        # estimate - sign(estimate) * n * sqrt(r2^2) / (1 - r2) * |estimate| = 0
        # => n * r2 / (1 - r2) = 1
        # => r2 = 1 / (n + 1)
        partial_r2_threshold = 1.0 / (n_confounders + 1)

        # The estimate passes if the bias-corrected estimate is still
        # in the same direction (or if the confounding is too weak to nullify)
        passed = np.sign(bias_corrected) == np.sign(estimate)

        return SensitivityResult(
            original_estimate=estimate,
            bias_corrected_estimate=float(bias_corrected),
            confounding_risk_ratio=float(crr),
            partial_r2_threshold=float(partial_r2_threshold),
            n_confounders=n_confounders,
            r2_treatment=r2_treatment,
            r2_outcome=r2_outcome,
            passed=bool(passed),
        )

    def robustness_value(
        self,
        estimate: float,
        se: float,
    ) -> RobustnessResult:
        """Compute the robustness value (Cinelli & Hazlett 2020).

        The robustness value (RV) is the minimum partial R-squared of an
        unobserved confounder with both treatment and outcome that would
        reduce the point estimate to zero (i.e., make the effect indistinguishable
        from zero).

        RV = (t^2 / (t^2 + df)) where t = estimate / se

        For large samples (df -> infinity): RV = t^2 / (t^2 + 1)

        A RV of 0.05 means a confounder explaining 5% of the residual variance
        in both treatment and outcome would nullify the result. A RV of 0.30
        means it would need to explain 30%, indicating high robustness.

        Args:
            estimate: The causal effect point estimate.
            se: The standard error of the estimate.

        Returns:
            RobustnessResult with the computed RV.
        """
        if se <= 0:
            raise ValueError("Standard error must be positive")

        t_statistic = estimate / se

        # Robustness value: the minimum R2 that would reduce the estimate to zero
        # Using the t-statistic based formula:
        # RV = t^2 / (t^2 + 1) for the simplified case
        # This represents the partial R-squared threshold
        t_squared = t_statistic ** 2
        rv = t_squared / (t_squared + 1)

        # Interpretation
        if rv < 0.01:
            interpretation = (
                "Very fragile: a confounder explaining <1% of residual variance "
                "in both treatment and outcome would nullify this result."
            )
        elif rv < 0.05:
            interpretation = (
                "Somewhat fragile: a confounder explaining 1-5% of residual variance "
                "in both treatment and outcome would nullify this result."
            )
        elif rv < 0.15:
            interpretation = (
                "Moderately robust: a confounder would need to explain 5-15% of "
                "residual variance in both treatment and outcome to nullify this result."
            )
        elif rv < 0.30:
            interpretation = (
                "Robust: a confounder would need to explain 15-30% of residual "
                "variance in both treatment and outcome to nullify this result."
            )
        else:
            interpretation = (
                "Highly robust: a confounder would need to explain >30% of residual "
                "variance in both treatment and outcome to nullify this result."
            )

        return RobustnessResult(
            robustness_value=float(rv),
            estimate=estimate,
            standard_error=se,
            t_statistic=float(t_statistic),
            interpretation=interpretation,
        )

    def placebo_test_runner(
        self,
        refuter: "Refuter",
        graph: "CausalGraph",
        treatment: str,
        outcome: str,
        data: pd.DataFrame,
        n_iterations: int = 100,
        seed: Optional[int] = None,
    ) -> PlaceboResult:
        """Run placebo test by estimating effect on a pseudo-outcome.

        Creates a random pseudo-outcome and estimates the "effect" of the
        treatment on it. Under a valid causal model, this effect should be
        close to zero. Repeating this n_iterations times gives a distribution
        of placebo effects.

        The original estimate is then compared against this distribution:
        if the original estimate is far from the placebo distribution,
        the result is more credible.

        Args:
            refuter: a Refuter instance for estimating effects.
            graph: the causal graph.
            treatment: treatment variable name.
            outcome: outcome variable name (used to determine residual structure).
            data: observational data.
            n_iterations: number of placebo iterations.
            seed: random seed for reproducibility.

        Returns:
            PlaceboResult with the distribution of placebo effects.
        """
        if n_iterations < 10:
            raise ValueError("n_iterations should be >= 10 for meaningful distribution")

        rng = np.random.default_rng(seed)

        # Get original effect estimate
        original_effect = refuter._original_value

        # Run placebo tests: estimate treatment effect on random pseudo-outcomes
        placebo_effects: List[float] = []

        for i in range(n_iterations):
            # Create a random pseudo-outcome (independent of treatment)
            pseudo_outcome_name = f"__pseudo_outcome_{i}__"
            data_copy = data.copy()
            data_copy[pseudo_outcome_name] = rng.standard_normal(len(data_copy))

            # Estimate the "effect" of treatment on pseudo-outcome
            # Since the pseudo-outcome is random noise, this should be ~0
            try:
                # Add the pseudo-outcome to the graph
                placebo_graph = _add_pseudo_outcome(graph, pseudo_outcome_name)
                estimator = ParameterEstimator(placebo_graph)
                # Use adjustment set from the original graph if available
                adj_set = _identify_adjustment_set_for_placebo(graph, treatment, outcome)
                effect_result = estimator.estimate_effect(
                    treatment=treatment,
                    outcome=pseudo_outcome_name,
                    data=data_copy,
                    adjustment_set=adj_set,
                )
                placebo_effects.append(effect_result.estimate)
            except Exception as e:
                logger.warning(
                    "Placebo iteration %d failed: %s", i, e
                )
                continue

        if len(placebo_effects) < 5:
            raise RuntimeError(
                f"Too many placebo iterations failed: {len(placebo_effects)} "
                f"out of {n_iterations}"
            )

        placebo_arr = np.array(placebo_effects)
        mean_effect = float(np.mean(placebo_arr))
        std_effect = float(np.std(placebo_arr))

        # P-value: how extreme is the original estimate relative to placebo distribution?
        # Using the empirical distribution of placebo effects
        if std_effect > 0:
            # Two-sided p-value based on normal approximation to placebo distribution
            z_score = abs(original_effect - mean_effect) / std_effect
            p_value = float(2 * (1 - stats.norm.cdf(z_score)))
        else:
            # If all placebo effects are identical (very unlikely), use empirical p-value
            n_extreme = np.sum(np.abs(placebo_arr - mean_effect) >= abs(original_effect - mean_effect))
            p_value = float(n_extreme / len(placebo_arr))

        # The result "passes" if the original estimate is significantly
        # different from the placebo distribution (p < 0.05)
        passed = p_value < 0.05

        return PlaceboResult(
            placebo_effects=placebo_arr,
            mean_effect=mean_effect,
            std_effect=std_effect,
            original_estimate=original_effect,
            p_value=p_value,
            passed=passed,
        )


# -- Internal helper functions --


def _add_pseudo_outcome(graph: CausalGraph, pseudo_outcome_name: str) -> CausalGraph:
    """Return a copy of the graph with a pseudo-outcome node (no causal edges)."""
    new_nodes = list(graph.nodes)
    if pseudo_outcome_name not in new_nodes:
        new_nodes.append(pseudo_outcome_name)
    return CausalGraph(
        nodes=new_nodes,
        edges=list(graph.edges),
        discovery_method="placebo_test",
    )


def _identify_adjustment_set_for_placebo(
    graph: CausalGraph, treatment: str, outcome: str
) -> Optional[Set[str]]:
    """Identify the adjustment set for the original (treatment, outcome) pair.

    This set is reused for the placebo test since the pseudo-outcome has no
    causal edges, so the same adjustment set should work.
    """
    backdoor = BackdoorCriterion(graph)
    result = backdoor.identify_adjustment_set(treatment, outcome)
    if result is not None:
        return set(result.variables)
    return None


# -- Module-level convenience functions --


def sensitivity_to_unobserved_confounder(
    estimate: float,
    se: float,
    n_confounders: int = 1,
    r2_treatment: float = 0.1,
    r2_outcome: float = 0.1,
) -> SensitivityResult:
    """Convenience function for sensitivity analysis.

    Computes how strong an unobserved confounder would need to be to
    explain away the estimated causal effect.

    Args:
        estimate: The causal effect point estimate.
        se: The standard error of the estimate.
        n_confounders: Number of hypothetical unobserved confounders.
        r2_treatment: Partial R-squared of confounder(s) with treatment.
        r2_outcome: Partial R-squared of confounder(s) with outcome.

    Returns:
        SensitivityResult with bias-corrected estimate and thresholds.

    Example:
        >>> result = sensitivity_to_unobserved_confounder(0.5, 0.1)
        >>> print(result.bias_corrected_estimate)
    """
    analyzer = SensitivityAnalyzer()
    return analyzer.sensitivity_to_unobserved_confounder(
        estimate, se, n_confounders, r2_treatment, r2_outcome
    )


def robustness_value(
    estimate: float,
    se: float,
) -> RobustnessResult:
    """Convenience function for computing the robustness value.

    The robustness value is the minimum partial R-squared of an unobserved
    confounder with both treatment and outcome that would reduce the estimate
    to zero (Cinelli & Hazlett 2020).

    Args:
        estimate: The causal effect point estimate.
        se: The standard error of the estimate.

    Returns:
        RobustnessResult with the computed RV.

    Example:
        >>> result = robustness_value(0.5, 0.1)
        >>> print(f"RV = {result.robustness_value:.3f}")
    """
    analyzer = SensitivityAnalyzer()
    return analyzer.robustness_value(estimate, se)


def placebo_test(
    refuter: "Refuter",
    graph: "CausalGraph",
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    n_iterations: int = 100,
    seed: Optional[int] = None,
) -> PlaceboResult:
    """Convenience function for running placebo tests.

    Estimates the effect of treatment on random pseudo-outcomes to create
    a null distribution. The original estimate should be significantly
    different from this distribution for the result to be credible.

    Args:
        refuter: a Refuter instance for estimating effects.
        graph: the causal graph.
        treatment: treatment variable name.
        outcome: outcome variable name.
        data: observational data.
        n_iterations: number of placebo iterations.
        seed: random seed for reproducibility.

    Returns:
        PlaceboResult with the distribution of placebo effects.

    Example:
        >>> result = placebo_test(refuter, graph, "X", "Y", data)
        >>> print(f"Placebo mean: {result.mean_effect:.4f}")
    """
    analyzer = SensitivityAnalyzer()
    return analyzer.placebo_test_runner(
        refuter, graph, treatment, outcome, data, n_iterations, seed
    )
