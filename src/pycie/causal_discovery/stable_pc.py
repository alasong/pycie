"""Stable-PC Algorithm (Colombo & Maathuis 2014)

An order-invariant variant of the PC algorithm for causal discovery.

The key difference from standard PC: instead of removing edges immediately
when a separating set is found, Stable-PC collects ALL separating sets for
the current depth level, then removes edges AFTER all tests at that depth
are done. This makes the skeleton discovery order-invariant — the result
does not depend on the order in which edges are processed.

Reference:
- Colombo, D., & Maathuis, M. H. (2014). Order-independent constraint-based
  causal structure learning. Journal of Machine Learning Research, 15, 3741-3782.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Set, Tuple, Callable
from itertools import combinations
import time
import warnings

from .types import (
    CausalGraph, CausalEdge, EdgeDirection,
    DiscoveryResult
)
from .independence_test import check_conditional_independence


class StablePCAlgorithm:
    """Stable-PC Algorithm implementation (Colombo & Maathuis 2014)

    Unlike the standard PC algorithm, this variant is order-invariant:
    the discovered skeleton does not depend on the order in which edges
    are processed. This is achieved by deferring edge removals until all
    conditional independence tests at a given depth level are complete.

    Example:
        >>> spc = StablePCAlgorithm(alpha=0.05, max_depth=2)
        >>> result = spc.discover(data)
        >>> print(result.graph)
    """

    def __init__(
        self,
        alpha: float = 0.05,
        max_depth: int = 3,
        indep_test: Optional[Callable] = None
    ):
        """Initialize Stableable-PC algorithm

        Args:
            alpha: significance level, default 0.05
            max_depth: maximum conditioning set size, default 3
            indep_test: custom conditional independence test function
                        If None, uses default partial correlation test
        """
        self.alpha = alpha
        self.max_depth = max_depth
        self.indep_test = indep_test

        # Test count
        self._num_tests = 0

    def discover(self, data: pd.DataFrame) -> DiscoveryResult:
        """Discover causal graph from data

        Args:
            data: observational data in DataFrame format

        Returns:
            DiscoveryResult containing the discovered causal graph and test info

        Raises:
            ValueError: if input data is invalid (empty, too few rows/columns)
        """
        # --- Input validation ---
        n_rows = len(data)
        n_cols = len(data.columns)

        if n_rows == 0:
            raise ValueError("Input data must have at least 1 row")

        if n_rows < 5:
            raise ValueError("Sample size too small for causal discovery (n < 5)")

        if n_cols < 2:
            raise ValueError("Need at least 2 variables for causal discovery")

        # Warn about zero-variance columns and filter them out
        zero_var_cols = [
            col for col in data.columns
            if pd.api.types.is_numeric_dtype(data[col]) and data[col].std() == 0
        ]
        if zero_var_cols:
            warnings.warn(
                f"Columns with zero variance will be skipped: {zero_var_cols}"
            )
            data = data.drop(columns=zero_var_cols)
            n_cols = len(data.columns)
            if n_cols < 2:
                raise ValueError(
                    "Need at least 2 variables with non-zero variance for causal discovery"
                )

        start_time = time.time()

        variables = list(data.columns)
        n = len(variables)

        # Warn if max_depth >= p
        effective_max_depth = min(self.max_depth, n - 1)
        if self.max_depth >= n:
            warnings.warn(
                f"max_depth ({self.max_depth}) >= number of variables ({n}); "
                f"capped to {n - 1}"
            )

        # Step 1: Build complete graph
        skeleton = self._build_complete_graph(variables)

        # Step 2: Stable skeleton discovery - batch edge removal per depth
        skeleton, sep_sets = self._discover_skeleton_stable(data, skeleton, effective_max_depth)

        # Step 3: Orientation - based on v-structures (same as standard PC)
        cpdag = self._orient_edges(skeleton, sep_sets, variables)

        # Step 4: Propagate orientations (same as standard PC)
        cpdag = self._propagate_orientations(cpdag)

        end_time = time.time()

        # Build result
        result = DiscoveryResult(
            graph=cpdag,
            method="Stable-PC",
            alpha=self.alpha,
            max_depth=effective_max_depth,
            skeleton_edges=n * (n - 1) // 2,
            oriented_edges=sum(1 for e in cpdag.edges
                               if e.direction == EdgeDirection.DIRECTED),
            execution_time=end_time - start_time,
            num_tests=self._num_tests
        )

        return result

    def _build_complete_graph(self, variables: List[str]) -> CausalGraph:
        """Build complete undirected graph"""
        edges = []
        for i, v1 in enumerate(variables):
            for v2 in variables[i+1:]:
                edges.append(CausalEdge(
                    source=v1, target=v2,
                    direction=EdgeDirection.UNDIRECTED,
                    confidence=1.0
                ))
        return CausalGraph(nodes=variables, edges=edges)

    def _discover_skeleton_stable(
        self,
        data: pd.DataFrame,
        graph: CausalGraph,
        effective_max_depth: int
    ) -> Tuple[CausalGraph, Dict[Tuple[str, str], Set[str]]]:
        """Stable skeleton discovery phase

        The key difference from standard PC: for each depth level, we first
        collect ALL edges to remove (with their separating sets), then
        remove them all at once. This ensures that the set of potential
        conditioning sets for any edge pair is determined at the START of
        each depth level, not modified mid-level by earlier edge removals.

        Args:
            data: observational data
            graph: complete undirected graph
            effective_max_depth: maximum depth to test (capped by n-1)

        Returns:
            (skeleton graph, separating set dictionary)
        """
        sep_sets: Dict[Tuple[str, str], Set[str]] = {}

        for depth in range(effective_max_depth + 1):
            # --- Stable variant: collect removals first, apply after ---

            # Capture the current adjacency snapshot at the START of this depth
            # This determines which neighbors are considered for conditioning sets
            adj_snapshot = self._build_adjacency_set(graph)

            # Collect all edges to remove at this depth level
            edges_to_remove: Set[Tuple[str, str]] = set()

            # Get edges that still exist at the start of this depth level
            edges_at_depth = list(graph.edges)

            for edge in edges_at_depth:
                x, y = edge.source, edge.target

                # Check edge still exists (may have been removed at a shallower depth)
                if not graph.has_edge(x, y):
                    continue

                # Use the snapshot adjacency for conditioning set candidates
                neighbors_x = adj_snapshot.get(x, set()) - {y}
                neighbors_y = adj_snapshot.get(y, set()) - {x}

                # Generate conditioning set candidates
                candidates = self._generate_condition_sets(
                    neighbors_x, neighbors_y, depth
                )

                for z in candidates:
                    # Perform conditional independence test
                    result = self._test_independence(data, x, y, list(z))

                    if result.independent:
                        # Mark edge for removal (but don't remove yet)
                        edge_key = self._edge_key(x, y)
                        edges_to_remove.add(edge_key)

                        # Record separating set
                        sep_sets[(x, y)] = set(z)
                        sep_sets[(y, x)] = set(z)

                        break  # Stop once a separating set is found

            # --- Apply all removals for this depth level at once ---
            for x, y in edges_to_remove:
                graph.remove_edge(x, y)

        return graph, sep_sets

    def _build_adjacency_set(self, graph: CausalGraph) -> Dict[str, Set[str]]:
        """Build a snapshot of the current adjacency structure.

        Returns a dict mapping each node to its set of neighbors.
        """
        adj: Dict[str, Set[str]] = {}
        for node in graph.nodes:
            adj[node] = set(graph.get_neighbors(node))
        return adj

    def _edge_key(self, x: str, y: str) -> Tuple[str, str]:
        """Canonical edge key (sorted) for deduplication."""
        return (x, y) if x < y else (y, x)

    def _generate_condition_sets(
        self,
        neighbors_x: Set[str],
        neighbors_y: Set[str],
        size: int
    ) -> List[Set[str]]:
        """Generate conditioning set candidates

        Prefer smaller conditioning sets to reduce number of tests.
        """
        # Merge neighbors
        all_neighbors = neighbors_x | neighbors_y

        if len(all_neighbors) < size:
            return []  # Insufficient neighbors

        # Generate subsets of given size
        candidates = []
        for combo in combinations(all_neighbors, size):
            candidates.append(set(combo))

        return candidates

    def _orient_edges(
        self,
        skeleton: CausalGraph,
        sep_sets: Dict[Tuple[str, str], Set[str]],
        variables: List[str]
    ) -> CausalGraph:
        """Determine edge directions based on v-structures.

        Identical to standard PC algorithm.

        Args:
            skeleton: skeleton graph
            sep_sets: separating sets
            variables: all variables

        Returns:
            CPDAG (partially directed graph)
        """
        cpdag = CausalGraph(nodes=variables, edges=list(skeleton.edges))

        # Find v-structures
        for y in variables:
            neighbors = list(cpdag.get_neighbors(y))

            for i, x in enumerate(neighbors):
                for z in neighbors[i+1:]:
                    # Check if X and Z are adjacent
                    if cpdag.has_edge(x, z):
                        continue  # Adjacent, not a v-structure

                    # Check if Y is in the separating set of X-Z
                    key = (x, z) if (x, z) in sep_sets else (z, x)
                    sep = sep_sets.get(key, set())

                    if y not in sep:
                        # Found v-structure: X -> Y <- Z
                        self._orient_v_structure(cpdag, x, y, z)

        return cpdag

    def _orient_v_structure(
        self,
        graph: CausalGraph,
        x: str, y: str, z: str
    ):
        """Orient a v-structure

        Convert X - Y - Z to X -> Y <- Z
        """
        # Find and update X-Y edge
        edge_xy = graph.get_edge(x, y)
        if edge_xy and edge_xy.direction == EdgeDirection.UNDIRECTED:
            graph.remove_edge(x, y)
            graph.add_edge(CausalEdge(
                source=x, target=y,
                direction=EdgeDirection.DIRECTED,
                confidence=edge_xy.confidence,
                orientation_confidence=0.9,
                discovery_method="PC_v_structure"
            ))

        # Find and update Z-Y edge
        edge_zy = graph.get_edge(z, y)
        if edge_zy and edge_zy.direction == EdgeDirection.UNDIRECTED:
            graph.remove_edge(z, y)
            graph.add_edge(CausalEdge(
                source=z, target=y,
                direction=EdgeDirection.DIRECTED,
                confidence=edge_zy.confidence,
                orientation_confidence=0.9,
                discovery_method="PC_v_structure"
            ))

    def _propagate_orientations(self, graph: CausalGraph) -> CausalGraph:
        """Propagate direction rules using Meek rules iteratively.

        Identical to standard PC algorithm.

        Args:
            graph: current graph

        Returns:
            Graph with more edges oriented
        """
        changed = True
        while changed:
            changed = False

            undirected_edges = [
                (e.source, e.target) for e in list(graph.edges)
                if e.direction == EdgeDirection.UNDIRECTED
            ]

            for x, y in undirected_edges:
                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R1: If A -> X and X - Y and A, Y not adjacent, orient X -> Y
                if not changed:
                    incoming_parents = graph.get_directed_neighbors(x, outgoing=False)
                    for a in incoming_parents:
                        if not graph.has_edge(a, y):
                            self._orient_edge(graph, x, y)
                            changed = True
                            break

                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R1 (mirror): If A -> Y and Y - X and A, X not adjacent, orient Y -> X
                if not changed:
                    incoming_parents = graph.get_directed_neighbors(y, outgoing=False)
                    for a in incoming_parents:
                        if not graph.has_edge(a, x):
                            self._orient_edge(graph, y, x)
                            changed = True
                            break

                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R2: If A -> X -> Y and A - Y (undirected), orient A -> Y
                if not changed:
                    outgoing_children = graph.get_directed_neighbors(x, outgoing=True)
                    for c in outgoing_children:
                        if c == y:
                            incoming_parents = graph.get_directed_neighbors(x, outgoing=False)
                            for a in incoming_parents:
                                edge_ay = graph.get_edge(a, y)
                                if edge_ay and edge_ay.direction == EdgeDirection.UNDIRECTED:
                                    self._orient_edge(graph, a, y)
                                    changed = True
                                    break
                            if changed:
                                break
                    else:
                        outgoing_children_y = graph.get_directed_neighbors(y, outgoing=True)
                        for c in outgoing_children_y:
                            if c == x:
                                incoming_parents = graph.get_directed_neighbors(y, outgoing=False)
                                for a in incoming_parents:
                                    edge_ax = graph.get_edge(a, x)
                                    if edge_ax and edge_ax.direction == EdgeDirection.UNDIRECTED:
                                        self._orient_edge(graph, a, x)
                                        changed = True
                                        break
                                if changed:
                                    break

                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R3: orient via R3 condition
                if not changed:
                    x_undirected = graph.get_neighbors(x) - graph.get_directed_neighbors(x, outgoing=False) - graph.get_directed_neighbors(x, outgoing=True)
                    for a in x_undirected:
                        if a == y:
                            continue
                        if not self._r3_condition(graph, a, x):
                            continue
                        self._orient_edge(graph, a, x)
                        changed = True
                        break

                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R3 mirror for Y
                if not changed:
                    y_undirected = graph.get_neighbors(y) - graph.get_directed_neighbors(y, outgoing=False) - graph.get_directed_neighbors(y, outgoing=True)
                    for b in y_undirected:
                        if b == x:
                            continue
                        if not self._r3_condition(graph, b, y):
                            continue
                        self._orient_edge(graph, b, y)
                        changed = True
                        break

                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R4: If orienting X - Y as Y -> X would create a cycle, orient X -> Y
                if not changed:
                    if self._would_create_cycle(graph, y, x):
                        self._orient_edge(graph, x, y)
                        changed = True

                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R4 mirror
                if not changed:
                    if self._would_create_cycle(graph, x, y):
                        self._orient_edge(graph, y, x)
                        changed = True

        return graph

    def _r3_condition(self, graph: CausalGraph, a: str, b: str) -> bool:
        """Check R3 condition for orienting A -> B."""
        a_children = graph.get_directed_neighbors(a, outgoing=True)

        for c in a_children:
            c_incoming = graph.get_directed_neighbors(c, outgoing=False)

            for d in c_incoming:
                if d == a:
                    continue
                if graph.has_edge(c, d):
                    continue
                d_children = graph.get_directed_neighbors(d, outgoing=True)
                if b in d_children:
                    return True

        return False

    def _would_create_cycle(self, graph: CausalGraph, source: str, target: str) -> bool:
        """Check if adding a directed edge source -> target would create a cycle."""
        from collections import deque

        visited: Set[str] = set()
        queue = deque([target])

        while queue:
            node = queue.popleft()
            if node == source:
                return True
            if node in visited:
                continue
            visited.add(node)

            for child in graph.get_directed_neighbors(node, outgoing=True):
                if child not in visited:
                    queue.append(child)

        return False

    def _orient_edge(self, graph: CausalGraph, source: str, target: str):
        """Orient an edge"""
        edge = graph.get_edge(source, target)
        if edge:
            graph.remove_edge(source, target)
            graph.add_edge(CausalEdge(
                source=source, target=target,
                direction=EdgeDirection.DIRECTED,
                confidence=edge.confidence,
                orientation_confidence=0.8,
                discovery_method="PC_propagation"
            ))

    def _test_independence(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        z: List[str]
    ) -> 'IndependenceTestResult':
        """Perform conditional independence test"""
        self._num_tests += 1

        if self.indep_test:
            return self.indep_test(data, x, y, z, self.alpha)

        try:
            from .independence_test import check_conditional_independence
            return check_conditional_independence(data, x, y, z, self.alpha)
        except ImportError:
            return self._simple_independence_test(data, x, y, z)

    def _simple_independence_test(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        z: List[str]
    ) -> 'IndependenceTestResult':
        """Conditional independence test using partial correlation + Fisher Z."""
        return check_conditional_independence(data, x, y, z, alpha=self.alpha)


def stable_pc_algorithm(
    data: pd.DataFrame,
    alpha: float = 0.05,
    max_depth: int = 3
) -> DiscoveryResult:
    """Convenience interface for Stable-PC algorithm

    Args:
        data: observational data
        alpha: significance level
        max_depth: maximum conditioning set size

    Returns:
        Causal discovery result
    """
    spc = StablePCAlgorithm(alpha=alpha, max_depth=max_depth)
    return spc.discover(data)
