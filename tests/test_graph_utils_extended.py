"""Extended graph utility tests.

Additional tests for SHD, precision/recall, F1, markov_blanket,
and adjacency matrix roundtrip with more complex graphs.
"""

import pytest
import numpy as np

from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection,
)
from pycie.causal_discovery.graph_utils import (
    compute_shd,
    compute_skeleton_precision_recall,
    compute_edge_f1,
    to_adjacency_matrix,
    from_adjacency_matrix,
    is_dag,
    markov_blanket,
)


def _make_graph(nodes, edges):
    return CausalGraph(nodes=list(nodes), edges=list(edges))


class TestSHDEdgeCases:
    """Edge case tests for SHD."""

    def test_both_empty(self):
        g1 = _make_graph(['A', 'B'], [])
        g2 = _make_graph(['A', 'B'], [])
        assert compute_shd(g1, g2) == 0

    def test_one_empty_one_full(self):
        edges = [CausalEdge('A', 'B', EdgeDirection.DIRECTED)]
        g_full = _make_graph(['A', 'B'], edges)
        g_empty = _make_graph(['A', 'B'], [])
        # Missing edge = 1
        assert compute_shd(g_empty, g_full) == 1
        assert compute_shd(g_full, g_empty) == 1

    def test_multiple_reversals(self):
        edges_true = [
            CausalEdge('A', 'B', EdgeDirection.DIRECTED),
            CausalEdge('C', 'B', EdgeDirection.DIRECTED),
        ]
        edges_est = [
            CausalEdge('B', 'A', EdgeDirection.DIRECTED),
            CausalEdge('B', 'C', EdgeDirection.DIRECTED),
        ]
        true_g = _make_graph(['A', 'B', 'C'], edges_true)
        est_g = _make_graph(['A', 'B', 'C'], edges_est)
        # Both edges reversed -> SHD = 2
        assert compute_shd(true_g, est_g) == 2

    def test_bidirected_vs_directed(self):
        true_g = _make_graph(
            ['A', 'B'],
            [CausalEdge('A', 'B', EdgeDirection.DIRECTED)],
        )
        est_g = _make_graph(
            ['A', 'B'],
            [CausalEdge('A', 'B', EdgeDirection.BIDIRECTED)],
        )
        # Skeleton matches, but est is bidirected (not directed)
        # The directed check: true has (A,B) directed, est does not have
        # a directed edge (A,B) -- it has BIDIRECTED which counts separately
        shd = compute_shd(true_g, est_g)
        # Since est has bidirected (not DIRECTED), the directed edge
        # (A,B) from true_g is missing in est_g -> +1 for missing skeleton
        # Wait: skeleton uses frozenset, so {A,B} is in both.
        # Then check direction: est has BIDIRECTED which makes both (A,B) and
        # (B,A) in est_dir_set. true has (A,B) in true_dir_set.
        # (A,B) in true_dir and (A,B) in est_dir -> match, no reversal.
        assert shd == 0


class TestSkeletonPrecisionRecallExtended:
    """Additional precision/recall tests."""

    def test_one_empty_one_full(self):
        true_g = _make_graph(
            ['A', 'B', 'C'],
            [CausalEdge('A', 'B', EdgeDirection.DIRECTED)],
        )
        est_g = _make_graph(['A', 'B', 'C'], [])
        p, r = compute_skeleton_precision_recall(true_g, est_g)
        assert p == 0.0  # no estimated edges
        assert r == 0.0  # no true edges found

    def test_superset(self):
        """Estimated has all true edges plus extras."""
        true_g = _make_graph(
            ['A', 'B', 'C'],
            [CausalEdge('A', 'B', EdgeDirection.DIRECTED)],
        )
        est_g = _make_graph(
            ['A', 'B', 'C'],
            [
                CausalEdge('A', 'B', EdgeDirection.DIRECTED),
                CausalEdge('B', 'C', EdgeDirection.DIRECTED),
            ],
        )
        p, r = compute_skeleton_precision_recall(true_g, est_g)
        assert p == 0.5  # 1 of 2 estimated correct
        assert r == 1.0  # 1 of 1 true found

    def test_subset(self):
        """Estimated has a subset of true edges."""
        true_g = _make_graph(
            ['A', 'B', 'C'],
            [
                CausalEdge('A', 'B', EdgeDirection.DIRECTED),
                CausalEdge('B', 'C', EdgeDirection.DIRECTED),
            ],
        )
        est_g = _make_graph(
            ['A', 'B', 'C'],
            [CausalEdge('A', 'B', EdgeDirection.DIRECTED)],
        )
        p, r = compute_skeleton_precision_recall(true_g, est_g)
        assert p == 1.0  # all estimated correct
        assert r == 0.5  # 1 of 2 true found


class TestEdgeF1Extended:
    """Additional F1 tests."""

    def test_completely_different_edges(self):
        true_g = _make_graph(
            ['A', 'B', 'C'],
            [CausalEdge('A', 'B', EdgeDirection.DIRECTED)],
        )
        est_g = _make_graph(
            ['A', 'B', 'C'],
            [CausalEdge('B', 'C', EdgeDirection.DIRECTED)],
        )
        assert compute_edge_f1(true_g, est_g) == 0.0

    def test_many_edges_partial_match(self):
        true_edges = [
            CausalEdge('A', 'B', EdgeDirection.DIRECTED),
            CausalEdge('B', 'C', EdgeDirection.DIRECTED),
            CausalEdge('C', 'D', EdgeDirection.DIRECTED),
            CausalEdge('D', 'E', EdgeDirection.DIRECTED),
        ]
        est_edges = [
            CausalEdge('A', 'B', EdgeDirection.DIRECTED),   # TP
            CausalEdge('B', 'C', EdgeDirection.DIRECTED),   # TP
            CausalEdge('C', 'A', EdgeDirection.DIRECTED),   # FP
            CausalEdge('E', 'D', EdgeDirection.DIRECTED),   # FP (reversed)
        ]
        true_g = _make_graph(['A', 'B', 'C', 'D', 'E'], true_edges)
        est_g = _make_graph(['A', 'B', 'C', 'D', 'E'], est_edges)

        tp = 2
        precision = tp / 4  # 2/4
        recall = tp / 4     # 2/4
        expected_f1 = 2 * precision * recall / (precision + recall)

        f1 = compute_edge_f1(true_g, est_g)
        assert f1 == pytest.approx(expected_f1)


class TestAdjacencyMatrixExtended:
    """Extended adjacency matrix tests."""

    def test_mixed_edge_types(self):
        """Graph with directed, undirected, and bidirected edges."""
        edges = [
            CausalEdge('A', 'B', EdgeDirection.DIRECTED),
            CausalEdge('B', 'C', EdgeDirection.UNDIRECTED),
            CausalEdge('C', 'D', EdgeDirection.BIDIRECTED),
        ]
        g = _make_graph(['A', 'B', 'C', 'D'], edges)
        mat = to_adjacency_matrix(g)
        assert mat.shape == (4, 4)
        assert mat[0, 1] == 1.0   # A -> B
        assert mat[1, 0] == 0.0
        assert mat[1, 2] == 0.5   # B - C
        assert mat[2, 1] == 0.5
        assert mat[2, 3] == 1.0   # C <-> D
        assert mat[3, 2] == 1.0

    def test_roundtrip_mixed(self):
        """Roundtrip for mixed edge types."""
        edges = [
            CausalEdge('A', 'B', EdgeDirection.DIRECTED),
            CausalEdge('B', 'C', EdgeDirection.UNDIRECTED),
            CausalEdge('C', 'D', EdgeDirection.BIDIRECTED),
        ]
        orig = _make_graph(['A', 'B', 'C', 'D'], edges)
        mat = to_adjacency_matrix(orig)
        recovered = from_adjacency_matrix(mat, orig.nodes)

        # Check directed edges
        orig_dir = {(e.source, e.target) for e in orig.edges
                    if e.direction == EdgeDirection.DIRECTED}
        rec_dir = {(e.source, e.target) for e in recovered.edges
                   if e.direction == EdgeDirection.DIRECTED}
        assert orig_dir == rec_dir

        # Check undirected
        orig_undir = {frozenset((e.source, e.target)) for e in orig.edges
                      if e.direction == EdgeDirection.UNDIRECTED}
        rec_undir = {frozenset((e.source, e.target)) for e in recovered.edges
                     if e.direction == EdgeDirection.UNDIRECTED}
        assert orig_undir == rec_undir

        # Check bidirected
        orig_bi = {frozenset((e.source, e.target)) for e in orig.edges
                   if e.direction == EdgeDirection.BIDIRECTED}
        rec_bi = {frozenset((e.source, e.target)) for e in recovered.edges
                  if e.direction == EdgeDirection.BIDIRECTED}
        assert orig_bi == rec_bi


class TestIsDAGExtended:
    """Additional DAG check tests."""

    def test_self_loop(self):
        """A -> A is a cycle."""
        g = _make_graph(
            ['A'],
            [CausalEdge('A', 'A', EdgeDirection.DIRECTED)],
        )
        assert is_dag(g) is False

    def test_bidirected_edges_ignored(self):
        """Bidirected edges should not affect DAG check."""
        g = _make_graph(
            ['A', 'B'],
            [CausalEdge('A', 'B', EdgeDirection.BIDIRECTED)],
        )
        assert is_dag(g) is True

    def test_long_cycle(self):
        """A -> B -> C -> D -> A is a cycle."""
        g = _make_graph(
            ['A', 'B', 'C', 'D'],
            [
                CausalEdge('A', 'B', EdgeDirection.DIRECTED),
                CausalEdge('B', 'C', EdgeDirection.DIRECTED),
                CausalEdge('C', 'D', EdgeDirection.DIRECTED),
                CausalEdge('D', 'A', EdgeDirection.DIRECTED),
            ]
        )
        assert is_dag(g) is False

    def test_diamond_dag(self):
        """Diamond DAG: A -> B, A -> C, B -> D, C -> D."""
        g = _make_graph(
            ['A', 'B', 'C', 'D'],
            [
                CausalEdge('A', 'B', EdgeDirection.DIRECTED),
                CausalEdge('A', 'C', EdgeDirection.DIRECTED),
                CausalEdge('B', 'D', EdgeDirection.DIRECTED),
                CausalEdge('C', 'D', EdgeDirection.DIRECTED),
            ]
        )
        assert is_dag(g) is True


class TestMarkovBlanketExtended:
    """Additional Markov blanket tests."""

    def test_chain_end_node(self):
        """A -> B -> C. MB(C) = {B}."""
        g = _make_graph(
            ['A', 'B', 'C'],
            [
                CausalEdge('A', 'B', EdgeDirection.DIRECTED),
                CausalEdge('B', 'C', EdgeDirection.DIRECTED),
            ]
        )
        mb = markov_blanket(g, 'C')
        assert mb == {'B'}

    def test_fork_root(self):
        """A -> B, A -> C. MB(A) = {B, C}."""
        g = _make_graph(
            ['A', 'B', 'C'],
            [
                CausalEdge('A', 'B', EdgeDirection.DIRECTED),
                CausalEdge('A', 'C', EdgeDirection.DIRECTED),
            ]
        )
        mb = markov_blanket(g, 'A')
        assert mb == {'B', 'C'}

    def test_collider_child(self):
        """A -> B <- C. MB(B) = {A, C}."""
        g = _make_graph(
            ['A', 'B', 'C'],
            [
                CausalEdge('A', 'B', EdgeDirection.DIRECTED),
                CausalEdge('C', 'B', EdgeDirection.DIRECTED),
            ]
        )
        mb = markov_blanket(g, 'B')
        assert mb == {'A', 'C'}

    def test_confounder_structure(self):
        """Z -> X -> Y, Z -> Y.
        MB(X) = parents(X)={Z}, children(X)={Y}, spouses=parents(Y) excluding X={Z}.
        So MB(X) = {Z, Y}.
        """
        g = _make_graph(
            ['X', 'Y', 'Z'],
            [
                CausalEdge('Z', target='X', direction=EdgeDirection.DIRECTED),
                CausalEdge('X', target='Y', direction=EdgeDirection.DIRECTED),
                CausalEdge('Z', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )
        mb_x = markov_blanket(g, 'X')
        assert mb_x == {'Z', 'Y'}

        # MB(Y): parents={X, Z}, children={}, spouses=none
        mb_y = markov_blanket(g, 'Y')
        assert mb_y == {'X', 'Z'}

        # MB(Z): parents={}, children={X, Y}, spouses=parents(X) excluding Z={},
        # parents(Y) excluding Z = {X}
        mb_z = markov_blanket(g, 'Z')
        assert mb_z == {'X', 'Y'}

    def test_consecutive_chain_mb(self):
        """A -> B -> C -> D. MB(B) = {A, C}."""
        g = _make_graph(
            ['A', 'B', 'C', 'D'],
            [
                CausalEdge('A', 'B', EdgeDirection.DIRECTED),
                CausalEdge('B', 'C', EdgeDirection.DIRECTED),
                CausalEdge('C', 'D', EdgeDirection.DIRECTED),
            ]
        )
        mb_b = markov_blanket(g, 'B')
        assert mb_b == {'A', 'C'}

        mb_c = markov_blanket(g, 'C')
        assert mb_c == {'B', 'D'}

    def test_node_with_many_neighbors(self):
        """Hub node: A -> B, A -> C, A -> D, E -> A."""
        g = _make_graph(
            ['A', 'B', 'C', 'D', 'E'],
            [
                CausalEdge('A', 'B', EdgeDirection.DIRECTED),
                CausalEdge('A', 'C', EdgeDirection.DIRECTED),
                CausalEdge('A', 'D', EdgeDirection.DIRECTED),
                CausalEdge('E', 'A', EdgeDirection.DIRECTED),
            ]
        )
        mb_a = markov_blanket(g, 'A')
        assert mb_a == {'E', 'B', 'C', 'D'}
