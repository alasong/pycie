"""Refutation module for causal effect validation.

Inspired by DoWhy's refutation testing patterns, this module provides
methods to validate the robustness of causal effect estimates:

- **placebo_test**: Replace treatment with random noise; effect should be ~0.
- **random_common_cause**: Add a random common cause; effect should not change significantly.
- **subset_validation**: Subsample the data; effect should remain similar.

Each method returns a dict with refutation results including whether the
original estimate passes the robustness check.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Set

from .types import CausalGraph, CausalEdge, EdgeDirection, CausalEffect
from .parameter_estimator import ParameterEstimator


def _estimate(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    method: str = "MLE",
) -> float:
    """Helper: estimate causal effect and return the point estimate."""
    estimator = ParameterEstimator(graph)
    result = estimator.estimate_effect(treatment, outcome, data, method=method)
    return result.estimate


def _extract_effect(original: Optional[CausalEffect]) -> float:
    """Extract numeric effect from a CausalEffect or use raw float."""
    if original is None:
        return 0.0
    if isinstance(original, CausalEffect):
        return original.estimate
    return float(original)


class Refuter:
    """Refutation tests for causal effect estimates.

    Args:
        graph: the causal graph used for estimation.
        treatment: treatment variable name.
        outcome: outcome variable name.
        data: observational data.
        original_effect: the original CausalEffect estimate to refute against.
            Can also be a raw float.

    Example:
        >>> refuter = Refuter(graph, "X", "Y", data, effect)
        >>> refuter.placebo_test()
        {'refutation_type': 'placebo_test', 'passed': True, ...}
    """

    def __init__(
        self,
        graph: CausalGraph,
        treatment: str,
        outcome: str,
        data: pd.DataFrame,
        original_effect: Optional[CausalEffect] = None,
    ):
        self.graph = graph
        self.treatment = treatment
        self.outcome = outcome
        self.data = data
        self.original_effect = original_effect
        self._original_value = _extract_effect(original_effect)

    def placebo_test(
        self,
        method: str = "MLE",
        tolerance: float = 0.1,
        seed: Optional[int] = None,
    ) -> Dict:
        """Placebo treatment test.

        Replaces the treatment variable with random noise and re-estimates
        the causal effect. A valid estimator should find an effect close to 0.

        Args:
            method: estimation method passed to ParameterEstimator.
            tolerance: absolute threshold for the new effect to be considered
                "close to 0". Default 0.1.
            seed: random seed for reproducibility.

        Returns:
            Dict with refutation results.
        """
        rng = np.random.default_rng(seed)
        data_copy = self.data.copy()

        # Replace treatment with random noise
        data_copy[self.treatment] = rng.standard_normal(len(data_copy))

        # Build a modified graph where the treatment has no incoming causal edges
        # (since we replaced it with noise, its parents no longer matter)
        modified_graph = self._remove_incoming_edges(self.treatment)

        new_effect = _estimate(
            modified_graph, self.treatment, self.outcome, data_copy, method
        )

        passed = abs(new_effect) < tolerance

        return {
            "refutation_type": "placebo_test",
            "passed": bool(passed),
            "original_effect": self._original_value,
            "new_effect": float(new_effect),
            "difference": float(abs(new_effect)),
            "tolerance": tolerance,
        }

    def random_common_cause(
        self,
        method: str = "MLE",
        tolerance: float = 0.1,
        seed: Optional[int] = None,
    ) -> Dict:
        """Random common cause test.

        Adds a random variable that affects both treatment and outcome,
        then re-estimates the causal effect. A robust estimator should
        find a similar effect to the original.

        Args:
            method: estimation method.
            tolerance: maximum allowed absolute change in the effect.
            seed: random seed.

        Returns:
            Dict with refutation results.
        """
        rng = np.random.default_rng(seed)
        data_copy = self.data.copy()
        n = len(data_copy)

        # Generate a random common cause
        common_cause_name = "__random_common_cause__"
        data_copy[common_cause_name] = rng.standard_normal(n)

        # Add edges from common cause to treatment and outcome in the graph
        modified_graph = self._add_common_cause(
            common_cause_name, self.treatment, self.outcome
        )

        new_effect = _estimate(
            modified_graph, self.treatment, self.outcome, data_copy, method
        )

        diff = abs(new_effect - self._original_value)
        passed = diff < tolerance

        return {
            "refutation_type": "random_common_cause",
            "passed": bool(passed),
            "original_effect": self._original_value,
            "new_effect": float(new_effect),
            "difference": float(diff),
            "tolerance": tolerance,
        }

    def subset_validation(
        self,
        method: str = "MLE",
        sample_fraction: float = 0.8,
        tolerance: float = 0.1,
        seed: Optional[int] = None,
    ) -> Dict:
        """Subset validation test.

        Randomly subsamples the data and re-estimates the causal effect.
        A robust estimator should produce a similar effect on the subset.

        Args:
            method: estimation method.
            sample_fraction: fraction of data to use (default 0.8).
            tolerance: maximum allowed absolute change in the effect.
            seed: random seed.

        Returns:
            Dict with refutation results.
        """
        rng = np.random.default_rng(seed)
        n = len(self.data)
        sample_size = int(n * sample_fraction)

        indices = rng.choice(n, size=sample_size, replace=False)
        subset = self.data.iloc[indices].copy()

        new_effect = _estimate(
            self.graph, self.treatment, self.outcome, subset, method
        )

        diff = abs(new_effect - self._original_value)
        passed = diff < tolerance

        return {
            "refutation_type": "subset_validation",
            "passed": bool(passed),
            "original_effect": self._original_value,
            "new_effect": float(new_effect),
            "difference": float(diff),
            "tolerance": tolerance,
            "sample_fraction": sample_fraction,
        }

    def run_all(
        self,
        method: str = "MLE",
        seed: Optional[int] = None,
    ) -> Dict[str, Dict]:
        """Run all refutation tests and return results.

        Args:
            method: estimation method.
            seed: random seed (used for all tests).

        Returns:
            Dict mapping test name to its result dict.
        """
        return {
            "placebo_test": self.placebo_test(method=method, seed=seed),
            "random_common_cause": self.random_common_cause(method=method, seed=seed),
            "subset_validation": self.subset_validation(method=method, seed=seed),
        }

    # -- Internal helpers --

    def _remove_incoming_edges(self, node: str) -> CausalGraph:
        """Return a copy of the graph with all incoming edges to *node* removed."""
        kept_edges = [
            e for e in self.graph.edges
            if not (e.target == node and e.direction == EdgeDirection.DIRECTED)
        ]
        return CausalGraph(
            nodes=list(self.graph.nodes),
            edges=kept_edges,
            discovery_method="refutation_modified",
        )

    def _add_common_cause(
        self, cause_name: str, treatment: str, outcome: str
    ) -> CausalGraph:
        """Return a copy of the graph with a new common cause node."""
        new_nodes = list(self.graph.nodes)
        if cause_name not in new_nodes:
            new_nodes.append(cause_name)

        new_edges = list(self.graph.edges)
        new_edges.extend([
            CausalEdge(
                source=cause_name, target=treatment, direction=EdgeDirection.DIRECTED
            ),
            CausalEdge(
                source=cause_name, target=outcome, direction=EdgeDirection.DIRECTED
            ),
        ])

        return CausalGraph(
            nodes=new_nodes,
            edges=new_edges,
            discovery_method="refutation_modified",
        )
