"""PC Algorithm (Peter-Clark Algorithm) - Core of Causal Discovery

Automatically discover causal graph structure from data.

Algorithm steps:
1. Skeleton discovery: start from complete graph, remove edges based on conditional independence
2. Orientation: determine edge directions based on v-structures and colliders
3. CPDAG output: Partially Directed Acyclic Graph (some directions determined)

References:
- Spirtes, Glymour, Scheines (2000) Causation, Prediction, and Search
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Set, Tuple, Callable, Deque
from dataclasses import dataclass, field
from itertools import combinations
from collections import deque
import time
import warnings

from .types import (
    CausalGraph, CausalEdge, EdgeDirection,
    DiscoveryResult, IndependenceTestResult
)
from .independence_test import check_conditional_independence


class PCAlgorithm:
    """PC Algorithm implementation

    Discover causal graph structure from observational data.

    Example:
        >>> pc = PCAlgorithm(alpha=0.05, max_depth=3)
        >>> result = pc.discover(data)
        >>> print(result.graph)
    """

    def __init__(
        self,
        alpha: float = 0.05,
        max_depth: int = 3,
        indep_test: Optional[Callable] = None
    ):
        """Initialize PC algorithm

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

        # Warn if max_depth >= p (will never find conditioning sets of that size)
        if self.max_depth >= n:
            warnings.warn(
                f"max_depth ({self.max_depth}) >= number of variables ({n}); "
                f"capped to {n - 1}"
            )
            self.max_depth = n - 1

        # Step 1: Build complete graph
        skeleton = self._build_complete_graph(variables)

        # Step 2: Skeleton discovery - remove independent edges
        skeleton, sep_sets = self._discover_skeleton(data, skeleton)

        # Step 3: Orientation - based on v-structures
        cpdag = self._orient_edges(skeleton, sep_sets, variables)

        # Step 4: Propagate orientations
        cpdag = self._propagate_orientations(cpdag)

        end_time = time.time()

        # Build result
        result = DiscoveryResult(
            graph=cpdag,
            method="PC",
            alpha=self.alpha,
            max_depth=self.max_depth,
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

    def _discover_skeleton(
        self,
        data: pd.DataFrame,
        graph: CausalGraph
    ) -> Tuple[CausalGraph, Dict[Tuple[str, str], Set[str]]]:
        """Skeleton discovery phase

        Start from complete graph, iteratively test conditional independence,
        remove independent edges, record separating sets.

        Args:
            data: observational data
            graph: complete undirected graph

        Returns:
            (skeleton graph, separating set dictionary)
        """
        sep_sets: Dict[Tuple[str, str], Set[str]] = {}

        # Test with increasing conditioning set sizes
        for depth in range(self.max_depth + 1):
            edges_to_check = list(graph.edges)

            for edge in edges_to_check:
                x, y = edge.source, edge.target

                # Get neighbors (as potential conditioning set)
                neighbors_x = graph.get_neighbors(x) - {y}
                neighbors_y = graph.get_neighbors(y) - {x}

                # Generate conditioning set candidates
                candidates = self._generate_condition_sets(
                    neighbors_x, neighbors_y, depth
                )

                for z in candidates:
                    # Perform conditional independence test
                    result = self._test_independence(data, x, y, list(z))

                    if result.independent:
                        # Remove edge
                        graph.remove_edge(x, y)

                        # Record separating set
                        sep_sets[(x, y)] = set(z)
                        sep_sets[(y, x)] = set(z)

                        break  # Stop once a separating set is found

        return graph, sep_sets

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
        """Determine edge directions

        Based on v-structures:
        If X - Y - Z, and Y is not in sep(X, Z),
        then determine direction as X -> Y <- Z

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
            # Find all neighbors of Y
            neighbors = list(cpdag.get_neighbors(y))

            # Check each pair of neighbors for v-structure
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
                        # Update edge directions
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
        """Propagate direction rules

        Apply all 4 Meek rules iteratively until convergence:
        R1: If A -> B and B - C and A, C not adjacent, orient B -> C
        R2: If A -> B -> C and A - C (undirected), orient A -> C
        R3: If A - B, and there exist D, E such that A -> D <- E and
             E -> B, with D, E not adjacent, orient A -> B
        R4: If orienting A - B as B -> A would create a cycle, orient A -> B

        Args:
            graph: current graph

        Returns:
            Graph with more edges oriented
        """
        changed = True
        while changed:
            changed = False

            # Collect all undirected edges to process (snapshot to avoid concurrent modification)
            undirected_edges = [
                (e.source, e.target) for e in list(graph.edges)
                if e.direction == EdgeDirection.UNDIRECTED
            ]

            for x, y in undirected_edges:
                # Re-check the edge still exists and is undirected
                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R1: If A -> X and X - Y and A, Y not adjacent, orient X -> Y
                # (A is a directed parent of X, A not adjacent to Y)
                if not changed:
                    incoming_parents = graph.get_directed_neighbors(x, outgoing=False)
                    for a in incoming_parents:
                        if not graph.has_edge(a, y):
                            self._orient_edge(graph, x, y)
                            changed = True
                            break

                # Re-check after R1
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

                # Re-check after R1 mirror
                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R2: If A -> X -> Y and A - Y (undirected), orient A -> Y
                if not changed:
                    outgoing_children = graph.get_directed_neighbors(x, outgoing=True)
                    for c in outgoing_children:
                        if c == y:
                            # X -> Y exists as directed, check for R2
                            # This means we need A -> X where A - Y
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
                        # Also check mirror: A -> Y -> X and A - X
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

                # Re-check after R2
                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R3: If A - B and there exist C, D such that A -> C <- D and D -> B,
                #     with C, D not adjacent, orient A -> B
                # Mirror: B - A and there exist C, D such that B -> C <- D and D -> A
                if not changed:
                    # Try orienting X -> Y via R3
                    # X's undirected neighbors are candidates for "A" in the rule
                    # We need: X - A, A -> C <- D, D -> X, C not adj to D
                    x_undirected = graph.get_neighbors(x) - graph.get_directed_neighbors(x, outgoing=False) - graph.get_directed_neighbors(x, outgoing=True)
                    for a in x_undirected:
                        if a == y:
                            continue
                        if not self._r3_condition(graph, a, x):
                            continue
                        self._orient_edge(graph, a, x)
                        changed = True
                        break

                # Re-check after R3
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

                # Re-check after R3 mirror
                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R4: If orienting X - Y as Y -> X would create a cycle, orient X -> Y
                if not changed:
                    if self._would_create_cycle(graph, y, x):
                        self._orient_edge(graph, x, y)
                        changed = True

                # Re-check after R4
                edge = graph.get_edge(x, y)
                if edge is None or edge.direction != EdgeDirection.UNDIRECTED:
                    continue

                # R4 mirror: If orienting Y - X as X -> Y would create a cycle, orient Y -> X
                if not changed:
                    if self._would_create_cycle(graph, x, y):
                        self._orient_edge(graph, y, x)
                        changed = True

        return graph

    def _r3_condition(self, graph: CausalGraph, a: str, b: str) -> bool:
        """Check R3 condition: if A - B and there exist C, D such that
        A -> C <- D and D -> B, with C and D not adjacent, orient A -> B.

        Args:
            graph: the current graph
            a: the source node (A)
            b: the target node (B), where A - B is undirected

        Returns:
            True if R3 condition is met for orienting A -> B
        """
        # A's directed children (A -> C)
        a_children = graph.get_directed_neighbors(a, outgoing=True)

        for c in a_children:
            # D's directed parents that are also parents of C (D -> C)
            c_incoming = graph.get_directed_neighbors(c, outgoing=False)

            for d in c_incoming:
                # Skip if D == A (must be distinct)
                if d == a:
                    continue
                # C and D must not be adjacent
                if graph.has_edge(c, d):
                    continue
                # D -> B must exist
                d_children = graph.get_directed_neighbors(d, outgoing=True)
                if b in d_children:
                    return True

        return False

    def _would_create_cycle(self, graph: CausalGraph, source: str, target: str) -> bool:
        """Check if adding a directed edge source -> target would create a cycle.

        This is equivalent to checking if there already exists a directed path
        from target to source. If so, adding source -> target closes the cycle.

        Args:
            graph: the current graph
            source: the proposed source node
            target: the proposed target node

        Returns:
            True if adding source -> target would create a cycle
        """
        # BFS from target to source, following only directed edges
        visited: Set[str] = set()
        queue: Deque[str] = deque([target])

        while queue:
            node = queue.popleft()
            if node == source:
                return True
            if node in visited:
                continue
            visited.add(node)

            # Follow outgoing directed edges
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
    ) -> IndependenceTestResult:
        """Perform conditional independence test

        If a custom test function is provided, use it;
        otherwise use the default partial correlation test.
        """
        self._num_tests += 1

        if self.indep_test:
            return self.indep_test(data, x, y, z, self.alpha)

        # Default to partial correlation test (delayed import to avoid circular dependency)
        try:
            from .independence_test import check_conditional_independence
            return check_conditional_independence(data, x, y, z, self.alpha)
        except ImportError:
            # If independence test module is not available, use simplified version
            return self._simple_independence_test(data, x, y, z)

    def _simple_independence_test(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        z: List[str]
    ) -> IndependenceTestResult:
        """Conditional independence test using partial correlation + Fisher Z."""
        return check_conditional_independence(data, x, y, z, alpha=self.alpha)


def pc_algorithm(
    data: pd.DataFrame,
    alpha: float = 0.05,
    max_depth: int = 3
) -> DiscoveryResult:
    """Convenience interface for PC algorithm

    Args:
        data: observational data
        alpha: significance level
        max_depth: maximum conditioning set size

    Returns:
        Causal discovery result
    """
    pc = PCAlgorithm(alpha=alpha, max_depth=max_depth)
    return pc.discover(data)