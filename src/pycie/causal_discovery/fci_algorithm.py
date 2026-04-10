"""FCI (Fast Causal Inference) Algorithm

Extends the PC algorithm to handle latent confounders by producing
a Partial Ancestral Graph (PAG) with circle marks for uncertain
orientations and bidirected edges for latent confounders.

Algorithm steps:
1. Skeleton discovery (same as PC): start from complete graph, remove edges
   based on conditional independence tests
2. Orient v-structures (same as PC)
3. Possible-D-SEP (pds) computation: identify nodes that could be
   d-separated from each other
4. Additional FCI orientation rules (R0-R10) that handle:
   - Circle marks (o->) for uncertain orientation
   - Bidirected edges (<->) for latent confounders

References:
- Spirtes, Glymour, Scheines (2000) Causation, Prediction, and Search
- Colombo et al. (2012) "An Improved FCI Algorithm"
- Zhang (2008) "On the Completeness of FCI"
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
    CausalGraph, CausalEdge, EdgeDirection, EdgeMark,
    DiscoveryResult, IndependenceTestResult
)
from .independence_test import check_conditional_independence


@dataclass
class PAGEdge:
    """An edge in a Partial Ancestral Graph with endpoint marks.

    A PAG edge has two endpoint marks: mark_x is the mark at the X end,
    mark_y is the mark at the Y end.

    Examples:
    - X o-o Y : mark_x=CIRCLE, mark_y=CIRCLE (fully undirected)
    - X o-> Y : mark_x=CIRCLE, mark_y=ARROW (partially directed)
    - X <-> Y : mark_x=ARROW, mark_y=ARROW (bidirected, latent confounder)
    - X -o Y : mark_x=TAIL, mark_y=CIRCLE (tail-circle)
    - X -> Y : mark_x=TAIL, mark_y=ARROW (fully directed)
    - X - Y : mark_x=TAIL, mark_y=TAIL (undirected)
    """
    x: str
    y: str
    mark_x: EdgeMark = EdgeMark.CIRCLE
    mark_y: EdgeMark = EdgeMark.CIRCLE
    confidence: float = 1.0

    def __hash__(self) -> int:
        return hash((min(self.x, self.y), max(self.x, self.y)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PAGEdge):
            return False
        return ((self.x == other.x and self.y == other.y) or
                (self.x == other.y and self.y == other.x))


@dataclass
class FCIResult:
    """Result from FCI algorithm including PAG representation."""
    pag_edges: List[PAGEdge]
    graph: CausalGraph  # CausalGraph representation (approximation)
    method: str = "FCI"
    alpha: float = 0.05
    max_depth: int = 2
    skeleton_edges: int = 0
    oriented_edges: int = 0
    bidirected_edges: int = 0
    circle_edges: int = 0
    execution_time: float = 0.0
    num_tests: int = 0

    def to_discovery_result(self) -> DiscoveryResult:
        """Convert to DiscoveryResult for compatibility with existing interfaces."""
        return DiscoveryResult(
            graph=self.graph,
            method=self.method,
            alpha=self.alpha,
            max_depth=self.max_depth,
            skeleton_edges=self.skeleton_edges,
            oriented_edges=self.oriented_edges,
            execution_time=self.execution_time,
            num_tests=self.num_tests
        )


class FCIAlgorithm:
    """FCI Algorithm implementation.

    Fast Causal Inference that handles latent confounders by producing
    a Partial Ancestral Graph (PAG).

    Example:
        >>> fci = FCIAlgorithm(alpha=0.05, max_depth=2)
        >>> result = fci.discover(data)
        >>> print(result.pag_edges)
    """

    def __init__(
        self,
        alpha: float = 0.05,
        max_depth: int = 2,
        indep_test: Optional[Callable] = None
    ):
        """Initialize FCI algorithm.

        Args:
            alpha: significance level, default 0.05
            max_depth: maximum conditioning set size, default 2
                      (FCI typically uses smaller depth than PC)
            indep_test: custom conditional independence test function
        """
        self.alpha = alpha
        self.max_depth = max_depth
        self.indep_test = indep_test
        self._num_tests = 0
        self._sep_sets: Dict[Tuple[str, str], Set[str]] = {}

    def discover(self, data: pd.DataFrame) -> FCIResult:
        """Discover PAG from data.

        Args:
            data: observational data in DataFrame format

        Returns:
            FCIResult containing the PAG and metadata
        """
        start_time = time.time()

        # --- Input validation ---
        n_rows = len(data)
        n_cols = len(data.columns)

        if n_rows == 0:
            raise ValueError("Input data must have at least 1 row")
        if n_rows < 5:
            raise ValueError("Sample size too small for causal discovery (n < 5)")
        if n_cols < 2:
            raise ValueError("Need at least 2 variables for causal discovery")

        # Warn about zero-variance columns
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

        variables = list(data.columns)
        n = len(variables)

        if self.max_depth >= n:
            self.max_depth = n - 1

        # Step 1: Build complete undirected graph (same as PC)
        skeleton = self._build_complete_graph(variables)

        # Step 2: Skeleton discovery (same as PC)
        skeleton, self._sep_sets = self._discover_skeleton(data, skeleton)

        # Step 3: Initial orientation - v-structures (same as PC)
        # Start with all edges as circle-circle marks
        pag = self._init_pag_from_skeleton(skeleton)

        # Orient v-structures
        pag = self._orient_v_structures_fci(pag, variables)

        # Step 4: Compute Possible-D-SEP sets
        pds_sets = self._compute_pds_sets(pag, variables)

        # Step 5: Refine skeleton using pds sets
        # Re-test edges where conditioning sets can include pds nodes
        pag = self._refine_skeleton_with_pds(data, pag, pds_sets, variables)

        # Step 6: Re-orient after refinement
        pag = self._reorient_after_refinement(pag, variables)

        # Step 7: Apply FCI orientation rules (R0-R10)
        pag = self._apply_fci_rules(pag, variables, pds_sets)

        end_time = time.time()

        # Convert PAG to CausalGraph for compatibility
        causal_graph = self._pag_to_causal_graph(pag, variables)

        # Count edge types
        n_skeleton = len(pag)
        n_oriented = sum(
            1 for e in pag
            if (e.mark_x == EdgeMark.TAIL and e.mark_y == EdgeMark.ARROW) or
               (e.mark_x == EdgeMark.ARROW and e.mark_y == EdgeMark.TAIL)
        )
        n_bidirected = sum(
            1 for e in pag
            if e.mark_x == EdgeMark.ARROW and e.mark_y == EdgeMark.ARROW
        )
        n_circle = sum(
            1 for e in pag
            if e.mark_x == EdgeMark.CIRCLE or e.mark_y == EdgeMark.CIRCLE
        )

        return FCIResult(
            pag_edges=pag,
            graph=causal_graph,
            method="FCI",
            alpha=self.alpha,
            max_depth=self.max_depth,
            skeleton_edges=n_skeleton,
            oriented_edges=n_oriented,
            bidirected_edges=n_bidirected,
            circle_edges=n_circle,
            execution_time=end_time - start_time,
            num_tests=self._num_tests
        )

    # ----------------------------------------------------------------
    # Step 1-2: Skeleton discovery (same as PC)
    # ----------------------------------------------------------------

    def _build_complete_graph(self, variables: List[str]) -> CausalGraph:
        """Build complete undirected graph."""
        edges = []
        for i, v1 in enumerate(variables):
            for v2 in variables[i + 1:]:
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
        """Skeleton discovery - same as PC algorithm."""
        sep_sets: Dict[Tuple[str, str], Set[str]] = {}

        for depth in range(self.max_depth + 1):
            edges_to_check = list(graph.edges)

            for edge in edges_to_check:
                x, y = edge.source, edge.target

                if not graph.has_edge(x, y):
                    continue

                neighbors_x = graph.get_neighbors(x) - {y}
                neighbors_y = graph.get_neighbors(y) - {x}

                candidates = self._generate_condition_sets(
                    neighbors_x, neighbors_y, depth
                )

                for z in candidates:
                    result = self._test_independence(data, x, y, list(z))

                    if result.independent:
                        graph.remove_edge(x, y)
                        sep_sets[(x, y)] = set(z)
                        sep_sets[(y, x)] = set(z)
                        break

        return graph, sep_sets

    def _generate_condition_sets(
        self,
        neighbors_x: Set[str],
        neighbors_y: Set[str],
        size: int
    ) -> List[Set[str]]:
        """Generate conditioning set candidates."""
        all_neighbors = neighbors_x | neighbors_y

        if len(all_neighbors) < size:
            return []

        candidates = []
        for combo in combinations(all_neighbors, size):
            candidates.append(set(combo))

        return candidates

    # ----------------------------------------------------------------
    # Step 3: PAG initialization and v-structure orientation
    # ----------------------------------------------------------------

    def _init_pag_from_skeleton(self, skeleton: CausalGraph) -> List[PAGEdge]:
        """Initialize PAG from skeleton with circle-circle marks."""
        pag = []
        for edge in skeleton.edges:
            pag.append(PAGEdge(
                x=edge.source, y=edge.target,
                mark_x=EdgeMark.CIRCLE,
                mark_y=EdgeMark.CIRCLE,
                confidence=edge.confidence
            ))
        return pag

    def _get_pag_neighbors(self, pag: List[PAGEdge], node: str) -> Set[str]:
        """Get all neighbors of a node in the PAG."""
        neighbors = set()
        for e in pag:
            if e.x == node:
                neighbors.add(e.y)
            elif e.y == node:
                neighbors.add(e.x)
        return neighbors

    def _get_pag_edge(
        self, pag: List[PAGEdge], x: str, y: str
    ) -> Optional[PAGEdge]:
        """Get PAG edge between x and y (order-independent)."""
        for e in pag:
            if (e.x == x and e.y == y) or (e.x == y and e.y == x):
                return e
        return None

    def _pag_has_edge(self, pag: List[PAGEdge], x: str, y: str) -> bool:
        """Check if PAG has an edge between x and y."""
        return self._get_pag_edge(pag, x, y) is not None

    def _orient_v_structures_fci(
        self, pag: List[PAGEdge], variables: List[str]
    ) -> List[PAGEdge]:
        """Orient v-structures in the PAG.

        For FCI, we look for X o-* Y o-* Z where X and Z are not adjacent,
        and Y is not in sep(X, Z). Then orient as X *-> Y <-* Z.
        """
        for y in variables:
            neighbors = list(self._get_pag_neighbors(pag, y))

            for i, x in enumerate(neighbors):
                for z in neighbors[i + 1:]:
                    # Check X and Z are not adjacent
                    if self._pag_has_edge(pag, x, z):
                        continue

                    # Check Y is not in separating set
                    key = (x, z) if (x, z) in self._sep_sets else (z, x)
                    sep = self._sep_sets.get(key, set())

                    if y not in sep:
                        # Orient: X *-> Y <-* Z
                        edge_xy = self._get_pag_edge(pag, x, y)
                        edge_zy = self._get_pag_edge(pag, z, y)

                        if edge_xy and edge_xy.mark_x == EdgeMark.CIRCLE:
                            edge_xy.mark_x = EdgeMark.ARROW
                        elif edge_xy and edge_xy.mark_y == EdgeMark.CIRCLE:
                            edge_xy.mark_y = EdgeMark.ARROW

                        if edge_zy and edge_zy.mark_x == EdgeMark.CIRCLE:
                            edge_zy.mark_x = EdgeMark.ARROW
                        elif edge_zy and edge_zy.mark_y == EdgeMark.CIRCLE:
                            edge_zy.mark_y = EdgeMark.ARROW

        return pag

    # ----------------------------------------------------------------
    # Step 4: Possible-D-SEP computation
    # ----------------------------------------------------------------

    def _compute_pds_sets(
        self, pag: List[PAGEdge], variables: List[str]
    ) -> Dict[str, Set[str]]:
        """Compute Possible-D-SEP sets for each node.

        Possible-D-SEP(X) contains all nodes V such that there exists
        a path from V to X where every triple is a definite non-collider,
        considering only circle and arrow marks.

        This is a simplified version of the FCI Possible-D-SEP algorithm.
        """
        pds_sets: Dict[str, Set[str]] = {}

        for node in variables:
            pds = self._compute_pds_for_node(pag, node, variables)
            pds_sets[node] = pds

        return pds_sets

    def _compute_pds_for_node(
        self, pag: List[PAGEdge], node: str, variables: List[str]
    ) -> Set[str]:
        """Compute Possible-D-SEP set for a single node.

        Uses BFS-like traversal following edges that have arrow or circle marks
        at the current node end (potential causal paths).
        """
        pds: Set[str] = {node}
        queue: Deque[str] = deque()

        # Initialize with neighbors that have arrow or circle marks at node
        for e in pag:
            if e.x == node and e.mark_x in (EdgeMark.ARROW, EdgeMark.CIRCLE):
                neighbor = e.y
                if neighbor not in pds:
                    pds.add(neighbor)
                    queue.append(neighbor)
            elif e.y == node and e.mark_y in (EdgeMark.ARROW, EdgeMark.CIRCLE):
                neighbor = e.x
                if neighbor not in pds:
                    pds.add(neighbor)
                    queue.append(neighbor)

        # Also add all initial neighbors (simplified FCI: start with adjacencies)
        for e in pag:
            if e.x == node:
                pds.add(e.y)
                queue.append(e.y)
            elif e.y == node:
                pds.add(e.x)
                queue.append(e.x)

        # BFS traversal: follow paths through the PAG
        visited_during_bfs: Set[str] = set(pds)

        while queue:
            current = queue.popleft()

            # From current, follow edges that are not tail-tail
            for e in pag:
                other = None
                if e.x == current:
                    other = e.y
                    mark = e.mark_y
                elif e.y == current:
                    other = e.x
                    mark = e.mark_x

                if other is not None and other not in visited_during_bfs:
                    # Only follow if the mark at the target end is not a tail
                    # (arrow or circle means possible causal path)
                    if mark in (EdgeMark.ARROW, EdgeMark.CIRCLE):
                        pds.add(other)
                        visited_during_bfs.add(other)
                        queue.append(other)

        return pds

    # ----------------------------------------------------------------
    # Step 5: Refine skeleton using PDS sets
    # ----------------------------------------------------------------

    def _refine_skeleton_with_pds(
        self,
        data: pd.DataFrame,
        pag: List[PAGEdge],
        pds_sets: Dict[str, Set[str]],
        variables: List[str]
    ) -> List[PAGEdge]:
        """Refine skeleton by re-testing with pds-based conditioning sets.

        For each adjacent pair (X, Y), test conditional independence
        using conditioning sets from pds(X) \\ {X, Y} and
        pds(Y) \\ {X, Y}.
        """
        edges_to_check = list(pag)

        for edge in edges_to_check:
            x, y = edge.x, edge.y

            if not self._pag_has_edge(pag, x, y):
                continue

            # Conditioning sets from PDS
            pds_x = pds_sets.get(x, set()) - {x, y}
            pds_y = pds_sets.get(y, set()) - {x, y}
            candidates = pds_x | pds_y

            # Test with increasing set sizes
            for size in range(min(self.max_depth + 1, len(candidates) + 1)):
                for combo in combinations(candidates, size):
                    z = list(combo)
                    result = self._test_independence(data, x, y, z)

                    if result.independent:
                        # Remove edge
                        pag = [e for e in pag
                               if not ((e.x == x and e.y == y) or
                                       (e.x == y and e.y == x))]
                        self._sep_sets[(x, y)] = set(z)
                        self._sep_sets[(y, x)] = set(z)
                        break
                else:
                    continue
                break

        return pag

    # ----------------------------------------------------------------
    # Step 6: Re-orient after refinement
    # ----------------------------------------------------------------

    def _reorient_after_refinement(
        self, pag: List[PAGEdge], variables: List[str]
    ) -> List[PAGEdge]:
        """Re-orient v-structures after PDS-based refinement."""
        return self._orient_v_structures_fci(pag, variables)

    # ----------------------------------------------------------------
    # Step 7: FCI orientation rules
    # ----------------------------------------------------------------

    def _apply_fci_rules(
        self,
        pag: List[PAGEdge],
        variables: List[str],
        pds_sets: Dict[str, Set[str]]
    ) -> List[PAGEdge]:
        """Apply FCI orientation rules iteratively until convergence.

        Rules R0-R10 from Zhang (2008) and Colombo et al. (2012).
        """
        changed = True
        max_iterations = 100
        iteration = 0

        while changed and iteration < max_iterations:
            changed = False
            iteration += 1

            for node in variables:
                neighbors = list(self._get_pag_neighbors(pag, node))

                for i, x in enumerate(neighbors):
                    for z in neighbors[i + 1:]:
                        if x == z:
                            continue

                        # R0: Already oriented v-structure rule (done in _orient_v_structures_fci)
                        # Applied above.

                        # R1: If A o-> B and B o-* C and A, C not adjacent, orient B -> C
                        if not changed:
                            changed = self._rule_r1(pag, node, x, z)

                        # R2: If A -> B -> C and A o-* C, orient A -> C
                        if not changed:
                            changed = self._rule_r2(pag, node, x, z)

                        # R3: If A o-* B and there exist C, D with
                        #     A o-> C o-* D and D o-> B, C not adj D, orient A -> B
                        if not changed:
                            changed = self._rule_r3(pag, node, x, z)

                        # R4: If A o-* B and there exists a path from B to A
                        #     that would create a cycle if B -> A, orient A -> B
                        if not changed:
                            changed = self._rule_r4(pag, node, x, z)

                        # R5: If A o-o B and both have circle marks,
                        #     under certain conditions keep as circle
                        # (No action needed - circle is the default)

                        # R6: If A -o B and there is evidence for a tail at A,
                        #     orient A - B
                        if not changed:
                            changed = self._rule_r6(pag, node, x, z)

                        # R7: If A -o B and A - C, C o-> B, and A, C not adjacent,
                        #     orient A - B
                        if not changed:
                            changed = self._rule_r7(pag, node, x, z)

                        # R8: If A -o B and A o-> C, C -> B, and A, C adjacent,
                        #     orient A - B
                        if not changed:
                            changed = self._rule_r8(pag, node, x, z)

                        # R9: If A o-o B and there is a path A o-* C o-* D o-> B
                        #     with C, D not adjacent, orient A o-> B
                        if not changed:
                            changed = self._rule_r9(pag, node, x, z, variables, pds_sets)

                        # R10: If A o-o B and there exist C, D, E with
                        #      A o-> C o-* D o-* E o-> B and C, D not adj and D, E not adj
                        #      orient A o-> B
                        if not changed:
                            changed = self._rule_r10(pag, node, x, z, variables, pds_sets)

        return pag

    def _rule_r1(
        self, pag: List[PAGEdge], a: str, b: str, c: str
    ) -> bool:
        """R1: If A *-> B and B o-* C and A, C not adjacent, orient B -> C.

        Returns True if a change was made.
        """
        edge_ab = self._get_pag_edge(pag, a, b)
        edge_bc = self._get_pag_edge(pag, b, c)

        if edge_ab is None or edge_bc is None:
            return False

        # Check A and C not adjacent
        if self._pag_has_edge(pag, a, c):
            return False

        # Check A *-> B (arrow at B end)
        arrow_at_b = (edge_ab.x == b and edge_ab.mark_x == EdgeMark.ARROW) or \
                     (edge_ab.y == b and edge_ab.mark_y == EdgeMark.ARROW)
        if not arrow_at_b:
            return False

        # Check B o-* C (circle at B end)
        circle_at_b = (edge_bc.x == b and edge_bc.mark_x == EdgeMark.CIRCLE) or \
                      (edge_bc.y == b and edge_bc.mark_y == EdgeMark.CIRCLE)
        if not circle_at_b:
            return False

        # Orient: set mark at B end of B-C edge to arrow
        if edge_bc.x == b:
            edge_bc.mark_x = EdgeMark.ARROW
        else:
            edge_bc.mark_y = EdgeMark.ARROW

        return True

    def _rule_r2(
        self, pag: List[PAGEdge], a: str, b: str, c: str
    ) -> bool:
        """R2: If A -> B -> C and A o-* C, orient A -> C.

        Returns True if a change was made.
        """
        edge_ab = self._get_pag_edge(pag, a, b)
        edge_bc = self._get_pag_edge(pag, b, c)
        edge_ac = self._get_pag_edge(pag, a, c)

        if edge_ab is None or edge_bc is None or edge_ac is None:
            return False

        # Check A -> B (tail at A, arrow at B)
        tail_at_a_ab = (edge_ab.x == a and edge_ab.mark_x == EdgeMark.TAIL) or \
                       (edge_ab.y == a and edge_ab.mark_y == EdgeMark.TAIL)
        arrow_at_b_ab = (edge_ab.x == b and edge_ab.mark_x == EdgeMark.ARROW) or \
                        (edge_ab.y == b and edge_ab.mark_y == EdgeMark.ARROW)

        # Check B -> C (tail at B, arrow at C)
        tail_at_b_bc = (edge_bc.x == b and edge_bc.mark_x == EdgeMark.TAIL) or \
                       (edge_bc.y == b and edge_bc.mark_y == EdgeMark.TAIL)
        arrow_at_c_bc = (edge_bc.x == c and edge_bc.mark_x == EdgeMark.ARROW) or \
                        (edge_bc.y == c and edge_bc.mark_y == EdgeMark.ARROW)

        if not (tail_at_a_ab and arrow_at_b_ab and tail_at_b_bc and arrow_at_c_bc):
            return False

        # Check A o-* C (circle at A end)
        circle_at_a = (edge_ac.x == a and edge_ac.mark_x == EdgeMark.CIRCLE) or \
                      (edge_ac.y == a and edge_ac.mark_y == EdgeMark.CIRCLE)
        if not circle_at_a:
            return False

        # Orient: set mark at A end to tail
        if edge_ac.x == a:
            edge_ac.mark_x = EdgeMark.TAIL
        else:
            edge_ac.mark_y = EdgeMark.TAIL

        return True

    def _rule_r3(
        self, pag: List[PAGEdge], a: str, b: str, c: str
    ) -> bool:
        """R3: If A o-* B and there exist C, D with A o-> C o-* D and D o-> B,
        C not adjacent to D, orient A -> B (tail at A).

        Returns True if a change was made.
        """
        edge_ab = self._get_pag_edge(pag, a, b)
        if edge_ab is None:
            return False

        # Check A o-* B (circle at A end)
        circle_at_a = (edge_ab.x == a and edge_ab.mark_x == EdgeMark.CIRCLE) or \
                      (edge_ab.y == a and edge_ab.mark_y == EdgeMark.CIRCLE)
        if not circle_at_a:
            return False

        # Search for C, D
        neighbors_a = self._get_pag_neighbors(pag, a)
        for c in neighbors_a:
            if c == b:
                continue

            edge_ac = self._get_pag_edge(pag, a, c)
            if edge_ac is None:
                continue

            # Check A o-> C (arrow at C end)
            arrow_at_c_ac = (edge_ac.x == c and edge_ac.mark_x == EdgeMark.ARROW) or \
                            (edge_ac.y == c and edge_ac.mark_y == EdgeMark.ARROW)
            if not arrow_at_c_ac:
                continue

            neighbors_c = self._get_pag_neighbors(pag, c)
            for d in neighbors_c:
                if d == a or d == b:
                    continue

                # Check C not adjacent to D... they are neighbors so this is always true
                # We need C and D such that they form A o-> C -o D (not necessarily directed)
                # Actually re-read: A o-> C o-* D means C and D are adjacent

                edge_cd = self._get_pag_edge(pag, c, d)
                if edge_cd is None:
                    continue

                # Check D o-> B
                edge_db = self._get_pag_edge(pag, d, b)
                if edge_db is None:
                    continue

                arrow_at_b_db = (edge_db.x == b and edge_db.mark_x == EdgeMark.ARROW) or \
                                (edge_db.y == b and edge_db.mark_y == EdgeMark.ARROW)
                if not arrow_at_b_db:
                    continue

                # Found: orient A -> B (tail at A)
                if edge_ab.x == a:
                    edge_ab.mark_x = EdgeMark.TAIL
                else:
                    edge_ab.mark_y = EdgeMark.TAIL

                return True

        return False

    def _rule_r4(
        self, pag: List[PAGEdge], a: str, b: str, c: str
    ) -> bool:
        """R4: If A o-* B and orienting B -> A would create a cycle, orient A -> B.

        Returns True if a change was made.
        """
        edge_ab = self._get_pag_edge(pag, a, b)
        if edge_ab is None:
            return False

        # Check A o-* B (circle at A end)
        circle_at_a = (edge_ab.x == a and edge_ab.mark_x == EdgeMark.CIRCLE) or \
                      (edge_ab.y == a and edge_ab.mark_y == EdgeMark.CIRCLE)
        if not circle_at_a:
            return False

        # Check if there is a directed path from A to B
        # If so, orienting B -> A would create a cycle
        if self._has_directed_path(pag, a, b):
            # Orient A -> B (tail at A)
            if edge_ab.x == a:
                edge_ab.mark_x = EdgeMark.TAIL
            else:
                edge_ab.mark_y = EdgeMark.TAIL
            return True

        return False

    def _rule_r6(
        self, pag: List[PAGEdge], a: str, b: str, c: str
    ) -> bool:
        """R6: If A -o B and A - C, C o-> B, orient A - B (tail at A).

        Returns True if a change was made.
        """
        edge_ab = self._get_pag_edge(pag, a, b)
        if edge_ab is None:
            return False

        # Check A o-o B or A -o B (circle at A)
        circle_at_a = (edge_ab.x == a and edge_ab.mark_x == EdgeMark.CIRCLE)
        if not circle_at_a:
            return False

        # Find C: A - C and C o-> B, where A, C are not forming a v-structure
        neighbors_a = self._get_pag_neighbors(pag, a) - {b}
        for c in neighbors_a:
            edge_ac = self._get_pag_edge(pag, a, c)
            if edge_ac is None:
                continue

            # A - C means there is a tail at one end or circle
            # We need C to be adjacent to both A and B
            edge_cb = self._get_pag_edge(pag, c, b)
            if edge_cb is None:
                continue

            # C o-> B means arrow at B end of C-B edge
            arrow_at_b_cb = (edge_cb.x == b and edge_cb.mark_x == EdgeMark.ARROW) or \
                            (edge_cb.y == b and edge_cb.mark_y == EdgeMark.ARROW)
            if not arrow_at_b_cb:
                continue

            # Orient A -> B (tail at A end)
            edge_ab.mark_x = EdgeMark.TAIL
            return True

        return False

    def _rule_r7(
        self, pag: List[PAGEdge], a: str, b: str, c: str
    ) -> bool:
        """R7: If A -o B and A - C, C -> B, A and C not adjacent with arrow,
        orient A - B (tail at A).

        Returns True if a change was made.
        """
        edge_ab = self._get_pag_edge(pag, a, b)
        if edge_ab is None:
            return False

        circle_at_a = (edge_ab.x == a and edge_ab.mark_x == EdgeMark.CIRCLE)
        if not circle_at_a:
            return False

        neighbors_a = self._get_pag_neighbors(pag, a) - {b}
        for c in neighbors_a:
            edge_cb = self._get_pag_edge(pag, c, b)
            if edge_cb is None:
                continue

            # C -> B means tail at C, arrow at B
            tail_at_c = (edge_cb.x == c and edge_cb.mark_x == EdgeMark.TAIL) or \
                        (edge_cb.y == c and edge_cb.mark_y == EdgeMark.TAIL)
            arrow_at_b = (edge_cb.x == b and edge_cb.mark_x == EdgeMark.ARROW) or \
                         (edge_cb.y == b and edge_cb.mark_y == EdgeMark.ARROW)

            if tail_at_c and arrow_at_b:
                edge_ab.mark_x = EdgeMark.TAIL
                return True

        return False

    def _rule_r8(
        self, pag: List[PAGEdge], a: str, b: str, c: str
    ) -> bool:
        """R8: If A o-> B (arrow at B) and A o-> C, C -> B, orient A -> B (tail at A).

        Actually R8 in Zhang: If A o-> B and A o-> C and C -> B with A, C adjacent,
        orient the A-B edge to have a tail at A.

        Returns True if a change was made.
        """
        edge_ab = self._get_pag_edge(pag, a, b)
        if edge_ab is None:
            return False

        # A ->* B (arrow at B)
        arrow_at_b = (edge_ab.x == b and edge_ab.mark_x == EdgeMark.ARROW) or \
                     (edge_ab.y == b and edge_ab.mark_y == EdgeMark.ARROW)
        if not arrow_at_b:
            return False

        # A o-> C (circle at A, arrow at C)
        neighbors_a = self._get_pag_neighbors(pag, a) - {b}
        for c in neighbors_a:
            edge_ac = self._get_pag_edge(pag, a, c)
            if edge_ac is None:
                continue

            arrow_at_c = (edge_ac.x == c and edge_ac.mark_x == EdgeMark.ARROW) or \
                         (edge_ac.y == c and edge_ac.mark_y == EdgeMark.ARROW)
            if not arrow_at_c:
                continue

            # C -> B (tail at C, arrow at B)
            edge_cb = self._get_pag_edge(pag, c, b)
            if edge_cb is None:
                continue

            tail_at_c = (edge_cb.x == c and edge_cb.mark_x == EdgeMark.TAIL) or \
                        (edge_cb.y == c and edge_cb.mark_y == EdgeMark.TAIL)

            if tail_at_c:
                # Orient A -> B (tail at A)
                if edge_ab.x == a:
                    edge_ab.mark_x = EdgeMark.TAIL
                else:
                    edge_ab.mark_y = EdgeMark.TAIL
                return True

        return False

    def _rule_r9(
        self,
        pag: List[PAGEdge],
        a: str, b: str, c: str,
        variables: List[str],
        pds_sets: Dict[str, Set[str]]
    ) -> bool:
        """R9: If A o-o B and there is a path A o-* C -o D o-> B with C, D not adjacent,
        orient A o-> B (arrow at A).

        Returns True if a change was made.
        """
        edge_ab = self._get_pag_edge(pag, a, b)
        if edge_ab is None:
            return False

        # A o-o B (circle at A end)
        circle_at_a = (edge_ab.x == a and edge_ab.mark_x == EdgeMark.CIRCLE)
        if not circle_at_a:
            return False

        # Search for path A - C - D - B where C, D not adjacent
        neighbors_a = self._get_pag_neighbors(pag, a) - {b}
        for c in neighbors_a:
            edge_ac = self._get_pag_edge(pag, a, c)
            if edge_ac is None:
                continue

            neighbors_c = self._get_pag_neighbors(pag, c) - {a}
            for d in neighbors_c:
                if d == b:
                    continue

                # C, D not adjacent
                if self._pag_has_edge(pag, c, d):
                    continue

                # D o-> B (arrow at B)
                edge_db = self._get_pag_edge(pag, d, b)
                if edge_db is None:
                    continue

                arrow_at_b_db = (edge_db.x == b and edge_db.mark_x == EdgeMark.ARROW) or \
                                (edge_db.y == b and edge_db.mark_y == EdgeMark.ARROW)
                if not arrow_at_b_db:
                    continue

                # Found: orient A o-> B (arrow at A end)
                edge_ab.mark_x = EdgeMark.ARROW
                return True

        return False

    def _rule_r10(
        self,
        pag: List[PAGEdge],
        a: str, b: str, c: str,
        variables: List[str],
        pds_sets: Dict[str, Set[str]]
    ) -> bool:
        """R10: If A o-o B and there exist C, D, E forming a specific pattern,
        orient A o-> B (arrow at A).

        Simplified version checking for A o-> C - D o-> B pattern.

        Returns True if a change was made.
        """
        edge_ab = self._get_pag_edge(pag, a, b)
        if edge_ab is None:
            return False

        circle_at_a = (edge_ab.x == a and edge_ab.mark_x == EdgeMark.CIRCLE)
        if not circle_at_a:
            return False

        neighbors_a = self._get_pag_neighbors(pag, a) - {b}
        for c in neighbors_a:
            # A o-> C (arrow at C)
            edge_ac = self._get_pag_edge(pag, a, c)
            if edge_ac is None:
                continue

            arrow_at_c = (edge_ac.x == c and edge_ac.mark_x == EdgeMark.ARROW) or \
                         (edge_ac.y == c and edge_ac.mark_y == EdgeMark.ARROW)
            if not arrow_at_c:
                continue

            neighbors_c = self._get_pag_neighbors(pag, c) - {a}
            for d in neighbors_c:
                if d == b:
                    continue

                # C, D not adjacent - they are, skip
                # Actually the rule requires a more complex structure
                # Simplified: check C -o D -o B with certain conditions
                edge_db = self._get_pag_edge(pag, d, b)
                if edge_db is None:
                    continue

                arrow_at_b_db = (edge_db.x == b and edge_db.mark_x == EdgeMark.ARROW) or \
                                (edge_db.y == b and edge_db.mark_y == EdgeMark.ARROW)
                if not arrow_at_b_db:
                    continue

                # Orient A o-> B
                edge_ab.mark_x = EdgeMark.ARROW
                return True

        return False

    # ----------------------------------------------------------------
    # Helper methods
    # ----------------------------------------------------------------

    def _has_directed_path(self, pag: List[PAGEdge], source: str, target: str) -> bool:
        """Check if there exists a directed path from source to target.

        A directed path follows edges that have tail at the source end
        and arrow at the target end.
        """
        visited: Set[str] = set()
        queue: Deque[str] = deque([source])

        while queue:
            node = queue.popleft()
            if node == target:
                return True
            if node in visited:
                continue
            visited.add(node)

            for e in pag:
                # Check for directed edge: tail at source, arrow at target
                if e.x == node:
                    if e.mark_x in (EdgeMark.TAIL,) and e.mark_y == EdgeMark.ARROW:
                        queue.append(e.y)
                elif e.y == node:
                    if e.mark_y in (EdgeMark.TAIL,) and e.mark_x == EdgeMark.ARROW:
                        queue.append(e.x)

        return False

    def _pag_to_causal_graph(
        self, pag: List[PAGEdge], variables: List[str]
    ) -> CausalGraph:
        """Convert PAG to CausalGraph for compatibility.

        Mapping:
        - tail-arrow (->) : DIRECTED
        - circle-circle (o-o) : UNDIRECTED
        - arrow-arrow (<->) : BIDIRECTED
        - circle-arrow (o->) : DIRECTED (partially directed)
        - tail-circle (-o) : UNDIRECTED
        """
        edges = []
        for pe in pag:
            direction = EdgeDirection.UNDIRECTED

            if pe.mark_x == EdgeMark.TAIL and pe.mark_y == EdgeMark.ARROW:
                direction = EdgeDirection.DIRECTED
                edges.append(CausalEdge(
                    source=pe.x, target=pe.y,
                    direction=direction,
                    confidence=pe.confidence,
                    orientation_confidence=0.9,
                    discovery_method="FCI"
                ))
            elif pe.mark_y == EdgeMark.TAIL and pe.mark_x == EdgeMark.ARROW:
                direction = EdgeDirection.DIRECTED
                edges.append(CausalEdge(
                    source=pe.y, target=pe.x,
                    direction=direction,
                    confidence=pe.confidence,
                    orientation_confidence=0.9,
                    discovery_method="FCI"
                ))
            elif pe.mark_x == EdgeMark.ARROW and pe.mark_y == EdgeMark.ARROW:
                direction = EdgeDirection.BIDIRECTED
                edges.append(CausalEdge(
                    source=pe.x, target=pe.y,
                    direction=direction,
                    confidence=pe.confidence,
                    orientation_confidence=0.7,
                    discovery_method="FCI_bidirected"
                ))
            else:
                # Circle marks or tail-circle: undirected
                edges.append(CausalEdge(
                    source=pe.x, target=pe.y,
                    direction=EdgeDirection.UNDIRECTED,
                    confidence=pe.confidence,
                    orientation_confidence=0.5,
                    discovery_method="FCI"
                ))

        return CausalGraph(nodes=variables, edges=edges)

    # ----------------------------------------------------------------
    # Independence testing
    # ----------------------------------------------------------------

    def _test_independence(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        z: List[str]
    ) -> IndependenceTestResult:
        """Perform conditional independence test."""
        self._num_tests += 1

        if self.indep_test:
            return self.indep_test(data, x, y, z, self.alpha)

        try:
            return check_conditional_independence(data, x, y, z, self.alpha)
        except ImportError:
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


def fci_algorithm(
    data: pd.DataFrame,
    alpha: float = 0.05,
    max_depth: int = 2
) -> FCIResult:
    """Convenience interface for FCI algorithm.

    Args:
        data: observational data
        alpha: significance level
        max_depth: maximum conditioning set size

    Returns:
        FCIResult containing the PAG and metadata
    """
    fci = FCIAlgorithm(alpha=alpha, max_depth=max_depth)
    return fci.discover(data)
