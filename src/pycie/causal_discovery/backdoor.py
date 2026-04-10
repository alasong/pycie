"""Backdoor Criterion Module

Implements core algorithms for intervention identification: backdoor criterion, frontdoor criterion, adjustment set identification.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass
from itertools import combinations

from .types import (
    CausalGraph, CausalEdge, EdgeDirection,
    AdjustmentSet
)


class BackdoorCriterion:
    """Backdoor criterion implementation

    Used to identify valid adjustment sets for causal effect estimation.

    Backdoor criterion definition:
        A set Z satisfies the backdoor criterion (relative to X and Y) iff:
        1. Z blocks all backdoor paths from X to Y
        2. Z does not contain any descendants of X

    Example:
        >>> backdoor = BackdoorCriterion(graph)
        >>> adj_set = backdoor.find_adjustment_set("treatment", "outcome")
        >>> print(adj_set)
    """

    def __init__(self, graph: CausalGraph):
        """Initialize

        Args:
            graph: causal graph
        """
        self.graph = graph

    def satisfies_backdoor_criterion(
        self,
        treatment: str,
        outcome: str,
        adjustment_set: Set[str]
    ) -> bool:
        """Check if adjustment set satisfies backdoor criterion

        Args:
            treatment: intervention variable
            outcome: outcome variable
            adjustment_set: adjustment set

        Returns:
            Whether the backdoor criterion is satisfied
        """
        # Condition 1: adjustment set does not contain treatment's descendants
        descendants = self.graph.get_descendants(treatment)
        if adjustment_set & descendants:
            return False

        # Condition 2: adjustment set blocks all backdoor paths
        backdoor_paths = self._find_backdoor_paths(treatment, outcome)

        for path in backdoor_paths:
            if not self._is_blocked(path, adjustment_set):
                return False

        return True

    def identify_adjustment_set(
        self,
        treatment: str,
        outcome: str
    ) -> Optional[AdjustmentSet]:
        """Identify valid adjustment set

        Find the minimal adjustment set satisfying the backdoor criterion.

        Args:
            treatment: intervention variable
            outcome: outcome variable

        Returns:
            AdjustmentSet or None
        """
        # Get treatment's parent nodes as candidates
        candidates = self._get_backdoor_adjustment_candidates(treatment, outcome)

        # Try to find minimal adjustment set
        for size in range(len(candidates) + 1):
            for subset in combinations(candidates, size):
                adj_set = set(subset)

                if self.satisfies_backdoor_criterion(treatment, outcome, adj_set):
                    return AdjustmentSet(
                        variables=list(adj_set),
                        satisfies_backdoor=True,
                        satisfies_frontdoor=False,
                        identification_method="backdoor",
                        minimal=(size > 0)
                    )

        # If none found, check if no adjustment is needed
        if self.satisfies_backdoor_criterion(treatment, outcome, set()):
            return AdjustmentSet(
                variables=[],
                satisfies_backdoor=True,
                satisfies_frontdoor=False,
                identification_method="backdoor",
                minimal=True
            )

        return None

    def _find_backdoor_paths(self, treatment: str, outcome: str) -> List[List[str]]:
        """Find all backdoor paths

        Backdoor path: starts from treatment with an edge pointing to treatment
        """
        paths = []

        # Start search from treatment's parent nodes
        parents = self.graph.get_directed_neighbors(treatment, outgoing=False)

        for parent in parents:
            # Search for paths from parent to outcome
            parent_paths = self.graph.find_all_paths(parent, outcome, exclude={treatment})
            for path in parent_paths:
                # Full backdoor path: treatment <- parent -> ... -> outcome
                full_path = [treatment] + path
                paths.append(full_path)

        return paths

    def _is_blocked(self, path: List[str], conditioning_set: Set[str]) -> bool:
        """Determine if a path is blocked by the conditioning set

        Uses d-separation criterion:
        1. Path has a collider, and collider and its descendants are not in the conditioning set -> blocked
        2. Path has a non-collider that is in the conditioning set -> blocked
        """
        if len(path) < 3:
            return False

        for i in range(1, len(path) - 1):
            prev_node = path[i - 1]
            curr_node = path[i]
            next_node = path[i + 1]

            # Check if curr_node is a collider
            is_collider = self._is_collider(prev_node, curr_node, next_node)

            if is_collider:
                # Collider: if curr or its descendants are in conditioning set, path is open (not blocked)
                descendants = self.graph.get_descendants(curr_node)
                if curr_node in conditioning_set or (descendants & conditioning_set):
                    continue  # Path is open, check next node
                else:
                    return True  # Path is blocked
            else:
                # Non-collider: if in conditioning set, path is blocked
                if curr_node in conditioning_set:
                    return True

        return False  # Path not blocked

    def _is_collider(self, prev: str, curr: str, next: str) -> bool:
        """Determine if curr is a collider between prev and next

        Collider: prev -> curr <- next
        For undirected edges in CPDAG, conservatively treat as possibly pointing to curr
        """
        # Check if prev -> curr (directed towards curr, or undirected edge treated as possibly pointing to curr)
        edge_prev_curr = self.graph.get_edge(prev, curr)
        prev_to_curr = edge_prev_curr and (
            edge_prev_curr.direction == EdgeDirection.DIRECTED and
            edge_prev_curr.source == prev
        )
        prev_undirected = edge_prev_curr and (
            edge_prev_curr.direction == EdgeDirection.UNDIRECTED
        )

        # Check if next -> curr
        edge_next_curr = self.graph.get_edge(next, curr)
        next_to_curr = edge_next_curr and (
            edge_next_curr.direction == EdgeDirection.DIRECTED and
            edge_next_curr.source == next
        )
        next_undirected = edge_next_curr and (
            edge_next_curr.direction == EdgeDirection.UNDIRECTED
        )

        # At least one edge must be definitely pointing to curr to form a collider
        # When both edges are undirected, conservatively treat as possible collider
        if prev_to_curr and next_to_curr:
            return True
        if prev_to_curr and next_undirected:
            return True
        if prev_undirected and next_to_curr:
            return True
        if prev_undirected and next_undirected:
            return True  # Conservative: undirected edges treated as possible collider
        return False

    def _get_backdoor_adjustment_candidates(
        self,
        treatment: str,
        outcome: str
    ) -> Set[str]:
        """Get candidate variables for backdoor adjustment

        Candidate variables include:
        1. treatment's parent nodes
        2. outcome's parent nodes
        3. Common ancestors
        """
        candidates = set()

        # treatment's parent nodes
        candidates |= self.graph.get_directed_neighbors(treatment, outgoing=False)

        # outcome's parent nodes
        candidates |= self.graph.get_directed_neighbors(outcome, outgoing=False)

        # Exclude treatment and outcome
        candidates -= {treatment, outcome}

        # Exclude treatment's descendants
        descendants = self.graph.get_descendants(treatment)
        candidates -= descendants

        return candidates


def is_d_separated(
    graph: CausalGraph,
    x: str,
    y: str,
    z: Set[str]
) -> bool:
    """d-separation test

    Determine whether X and Y are d-separated given Z.

    Args:
        graph: causal graph
        x: variable X
        y: variable Y
        z: conditioning set

    Returns:
        Whether d-separated
    """
    backdoor = BackdoorCriterion(graph)

    # Find all paths
    all_paths = graph.find_all_paths(x, y)

    if not all_paths:
        return True  # No path, d-separated

    # Check if all paths are blocked
    for path in all_paths:
        if not backdoor._is_blocked(path, z):
            return False  # Unblocked path exists

    return True


def identify_adjustment_set(
    graph: CausalGraph,
    treatment: str,
    outcome: str
) -> Optional[AdjustmentSet]:
    """Convenience function to identify adjustment set

    Args:
        graph: causal graph
        treatment: intervention variable
        outcome: outcome variable

    Returns:
        AdjustmentSet or None
    """
    backdoor = BackdoorCriterion(graph)
    return backdoor.identify_adjustment_set(treatment, outcome)


def _find_all_directed_paths(
    graph: CausalGraph,
    source: str,
    target: str,
    max_depth: int = 10,
) -> List[List[str]]:
    """Find all directed paths from source to target (following edge direction only).

    A directed path is one where every edge is traversed in the source->target direction.
    """
    if source == target:
        return [[source]]

    all_paths: List[List[str]] = []
    visited: Set[str] = {source}

    def dfs(current: str, path: List[str], depth: int) -> None:
        if depth <= 0:
            return
        for neighbor in graph.get_directed_neighbors(current, outgoing=True):
            if neighbor in visited:
                continue
            if neighbor == target:
                all_paths.append(path + [neighbor])
            else:
                visited.add(neighbor)
                dfs(neighbor, path + [neighbor], depth - 1)
                visited.remove(neighbor)

    dfs(source, [source], max_depth)
    return all_paths


def satisfies_frontdoor_criterion(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    mediator_set: Set[str]
) -> bool:
    """Frontdoor criterion test (Pearl 1995).

    A set Z satisfies the front-door criterion relative to (X, Y) iff:
    (a) Z intercepts ALL directed paths from X to Y.
        Every directed path from X to Y passes through at least one node in Z.
    (b) There are NO unblocked backdoor paths from X to Z.
        No path from X to any z in Z that starts with an edge into X is unblocked.
    (c) ALL backdoor paths from Z to Y are blocked by X.
        Every path from any z in Z to Y that starts with an edge into z is
        blocked by conditioning on X.

    Args:
        graph: causal graph
        treatment: intervention variable X
        outcome: outcome variable Y
        mediator_set: mediator variables set Z

    Returns:
        Whether the front-door criterion is satisfied
    """
    backdoor = BackdoorCriterion(graph)

    # Condition (a): every directed path from treatment to outcome passes through mediator_set
    directed_paths = _find_all_directed_paths(graph, treatment, outcome)
    if directed_paths:
        for path in directed_paths:
            # path[0] is treatment, path[-1] is outcome; check interior nodes
            interior = set(path[1:-1])
            if not interior & mediator_set:
                return False  # This directed path avoids the mediator set
    # If no directed paths exist and mediator_set is non-empty, (a) is vacuously satisfied.
    # If no directed paths and mediator_set is empty, (a) is also vacuously satisfied.

    # Condition (b): no unblocked backdoor path from treatment to any z in mediator_set
    # A backdoor path from X to Z starts with an edge pointing INTO X.
    for z in mediator_set:
        # Find all undirected paths from X to z
        paths_xz = graph.find_all_paths(treatment, z)
        for path in paths_xz:
            if len(path) < 2:
                continue
            # Check if this is a backdoor path: first edge goes into X
            first_edge = graph.get_edge(treatment, path[1])
            if first_edge is None:
                continue
            is_backdoor = (
                first_edge.direction == EdgeDirection.DIRECTED
                and first_edge.source == path[1]  # path[1] -> treatment
            )
            if not is_backdoor:
                # This is not a backdoor path (it's a causal path X -> ... -> z)
                continue
            # Check if this backdoor path is unblocked (given empty conditioning set)
            if not backdoor._is_blocked(path, set()):
                return False  # Unblocked backdoor path from X to Z

    # Condition (c): all backdoor paths from each z in mediator_set to outcome are blocked by X
    for z in mediator_set:
        # Find all undirected paths from z to outcome
        paths_zy = graph.find_all_paths(z, outcome)
        for path in paths_zy:
            if len(path) < 2:
                continue
            # Check if this is a backdoor path: first edge goes into z
            first_edge = graph.get_edge(z, path[1])
            if first_edge is None:
                continue
            is_backdoor = (
                first_edge.direction == EdgeDirection.DIRECTED
                and first_edge.source == path[1]  # path[1] -> z
            )
            if not is_backdoor:
                # This is not a backdoor path
                continue
            # Check if this backdoor path is blocked by X
            if not backdoor._is_blocked(path, {treatment}):
                return False  # Unblocked backdoor path from Z to Y

    return True


def estimate_frontdoor_effect(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    frontdoor_set: Set[str],
    data: pd.DataFrame,
) -> float:
    """Estimate causal effect using the front-door adjustment formula.

    The front-door effect is computed as the product of two effects:
    1. Effect of treatment on frontdoor_set: P(Z | do(X))
    2. Effect of frontdoor_set on outcome, adjusting for treatment: P(Y | do(Z))

    For linear models, this is estimated via regression:
    - effect_1 = regression coefficient of treatment -> frontdoor_set
    - effect_2 = regression coefficient of frontdoor_set -> outcome (adjusting for treatment)
    - frontdoor_effect = effect_1 * effect_2

    Args:
        graph: causal graph
        treatment: treatment variable X
        outcome: outcome variable Y
        frontdoor_set: mediator set Z satisfying the front-door criterion
        data: observational data

    Returns:
        Estimated front-door causal effect of treatment on outcome
    """
    if not frontdoor_set:
        return 0.0

    # For a single mediator, compute via regression product.
    # For multiple mediators, use the first one as the primary mediator
    # (in practice, frontdoor_set is typically a singleton).
    mediator = list(frontdoor_set)[0]

    # Step 1: Estimate effect of treatment -> mediator
    # regress mediator on treatment
    X_t = np.column_stack([np.ones(len(data)), data[treatment].values])
    y_m = data[mediator].values
    beta_tm = np.linalg.lstsq(X_t, y_m, rcond=None)[0]
    effect_treatment_on_mediator = beta_tm[1]  # coefficient of treatment

    # Step 2: Estimate effect of mediator -> outcome, adjusting for treatment
    # regress outcome on mediator + treatment
    X_mo = np.column_stack([
        np.ones(len(data)),
        data[mediator].values,
        data[treatment].values,
    ])
    y_o = data[outcome].values
    beta_mo = np.linalg.lstsq(X_mo, y_o, rcond=None)[0]
    effect_mediator_on_outcome = beta_mo[1]  # coefficient of mediator

    # Step 3: Front-door effect = product of the two effects
    return effect_treatment_on_mediator * effect_mediator_on_outcome