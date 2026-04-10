"""Graph utility functions tests."""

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
    """Helper to build a CausalGraph."""
    return CausalGraph(nodes=list(nodes), edges=list(edges))


class TestComputeSHD:
    """Tests for compute_shd."""

    def test_identical_graphs(self):
        edges = [
            CausalEdge("A", "B", EdgeDirection.DIRECTED),
            CausalEdge("B", "C", EdgeDirection.DIRECTED),
        ]
        g = _make_graph(["A", "B", "C"], edges)
        assert compute_shd(g, g) == 0

    def test_missing_edge(self):
        true_g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.DIRECTED)],
        )
        est_g = _make_graph(["A", "B"], [])
        assert compute_shd(true_g, est_g) == 1

    def test_extra_edge(self):
        true_g = _make_graph(["A", "B"], [])
        est_g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.DIRECTED)],
        )
        assert compute_shd(true_g, est_g) == 1

    def test_direction_reversal(self):
        true_g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.DIRECTED)],
        )
        est_g = _make_graph(
            ["A", "B"],
            [CausalEdge("B", "A", EdgeDirection.DIRECTED)],
        )
        # Same skeleton, wrong direction -> +1
        assert compute_shd(true_g, est_g) == 1

    def test_undirected_vs_directed(self):
        true_g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.DIRECTED)],
        )
        est_g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.UNDIRECTED)],
        )
        # Same skeleton, est edge is undirected (not directed) -> no reversal
        # SHD counts 0 because skeleton matches and no directed edge in est
        # to mismatch with. The function correctly returns 0.
        assert compute_shd(true_g, est_g) == 0

    def test_complex_graph(self):
        """A -> B -> C, D -> B."""
        true_edges = [
            CausalEdge("A", "B", EdgeDirection.DIRECTED),
            CausalEdge("B", "C", EdgeDirection.DIRECTED),
            CausalEdge("D", "B", EdgeDirection.DIRECTED),
        ]
        true_g = _make_graph(["A", "B", "C", "D"], true_edges)

        # Estimated: A -> B, B -> C (missing D -> B), plus extra A -> C
        est_edges = [
            CausalEdge("A", "B", EdgeDirection.DIRECTED),
            CausalEdge("B", "C", EdgeDirection.DIRECTED),
            CausalEdge("A", "C", EdgeDirection.DIRECTED),
        ]
        est_g = _make_graph(["A", "B", "C", "D"], est_edges)

        # SHD: missing D-B (1), extra A-C (1) = 2
        assert compute_shd(true_g, est_g) == 2


class TestSkeletonPrecisionRecall:
    """Tests for compute_skeleton_precision_recall."""

    def test_perfect_match(self):
        edges = [CausalEdge("A", "B", EdgeDirection.DIRECTED)]
        g = _make_graph(["A", "B"], edges)
        p, r = compute_skeleton_precision_recall(g, g)
        assert p == 1.0
        assert r == 1.0

    def test_no_overlap(self):
        true_g = _make_graph(
            ["A", "B", "C"],
            [CausalEdge("A", "B", EdgeDirection.DIRECTED)],
        )
        est_g = _make_graph(
            ["A", "B", "C"],
            [CausalEdge("B", "C", EdgeDirection.DIRECTED)],
        )
        p, r = compute_skeleton_precision_recall(true_g, est_g)
        assert p == 0.0
        assert r == 0.0

    def test_partial_overlap(self):
        true_g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("B", "C", EdgeDirection.DIRECTED),
            ],
        )
        est_g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("A", "C", EdgeDirection.DIRECTED),
            ],
        )
        p, r = compute_skeleton_precision_recall(true_g, est_g)
        assert p == 0.5  # 1/2 estimated correct
        assert r == 0.5  # 1/2 true found

    def test_empty_graphs(self):
        true_g = _make_graph(["A", "B"], [])
        est_g = _make_graph(["A", "B"], [])
        p, r = compute_skeleton_precision_recall(true_g, est_g)
        assert p == 0.0
        assert r == 0.0

    def test_undirected_edges_count_in_skeleton(self):
        true_g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.UNDIRECTED)],
        )
        est_g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.DIRECTED)],
        )
        p, r = compute_skeleton_precision_recall(true_g, est_g)
        assert p == 1.0
        assert r == 1.0


class TestEdgeF1:
    """Tests for compute_edge_f1."""

    def test_perfect_match(self):
        edges = [CausalEdge("A", "B", EdgeDirection.DIRECTED)]
        g = _make_graph(["A", "B"], edges)
        assert compute_edge_f1(g, g) == 1.0

    def test_no_edges(self):
        g1 = _make_graph(["A", "B"], [])
        g2 = _make_graph(["A", "B"], [])
        assert compute_edge_f1(g1, g2) == 0.0

    def test_direction_mismatch(self):
        true_g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.DIRECTED)],
        )
        est_g = _make_graph(
            ["A", "B"],
            [CausalEdge("B", "A", EdgeDirection.DIRECTED)],
        )
        assert compute_edge_f1(true_g, est_g) == 0.0

    def test_partial_match(self):
        true_g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("B", "C", EdgeDirection.DIRECTED),
            ],
        )
        est_g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("A", "C", EdgeDirection.DIRECTED),
            ],
        )
        # TP=1, FP=1, FN=1 -> P=0.5, R=0.5 -> F1=0.5
        assert compute_edge_f1(true_g, est_g) == 0.5


class TestToAdjacencyMatrix:
    """Tests for to_adjacency_matrix."""

    def test_directed_edge(self):
        g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.DIRECTED)],
        )
        mat = to_adjacency_matrix(g)
        assert mat.shape == (2, 2)
        assert mat[0, 1] == 1.0
        assert mat[1, 0] == 0.0

    def test_undirected_edge(self):
        g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.UNDIRECTED)],
        )
        mat = to_adjacency_matrix(g)
        assert mat[0, 1] == 0.5
        assert mat[1, 0] == 0.5

    def test_bidirected_edge(self):
        g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.BIDIRECTED)],
        )
        mat = to_adjacency_matrix(g)
        assert mat[0, 1] == 1.0
        assert mat[1, 0] == 1.0

    def test_empty_graph(self):
        g = _make_graph(["A", "B", "C"], [])
        mat = to_adjacency_matrix(g)
        assert mat.shape == (3, 3)
        assert np.all(mat == 0)


class TestFromAdjacencyMatrix:
    """Tests for from_adjacency_matrix."""

    def test_directed_from_matrix(self):
        mat = np.array([[0, 1], [0, 0]])
        g = from_adjacency_matrix(mat, ["A", "B"])
        assert len(g.nodes) == 2
        assert len(g.edges) == 1
        assert g.edges[0].source == "A"
        assert g.edges[0].target == "B"
        assert g.edges[0].direction == EdgeDirection.DIRECTED

    def test_undirected_from_matrix(self):
        mat = np.array([[0, 0.5], [0.5, 0]])
        g = from_adjacency_matrix(mat, ["A", "B"])
        assert len(g.edges) == 1
        assert g.edges[0].direction == EdgeDirection.UNDIRECTED

    def test_bidirected_from_matrix(self):
        mat = np.array([[0, 1], [1, 0]])
        g = from_adjacency_matrix(mat, ["A", "B"])
        assert len(g.edges) == 1
        assert g.edges[0].direction == EdgeDirection.BIDIRECTED

    def test_roundtrip_directed(self):
        edges = [
            CausalEdge("A", "B", EdgeDirection.DIRECTED),
            CausalEdge("B", "C", EdgeDirection.DIRECTED),
        ]
        orig = _make_graph(["A", "B", "C"], edges)
        mat = to_adjacency_matrix(orig)
        recovered = from_adjacency_matrix(mat, orig.nodes)

        orig_dir = {(e.source, e.target) for e in orig.edges if e.direction == EdgeDirection.DIRECTED}
        rec_dir = {(e.source, e.target) for e in recovered.edges if e.direction == EdgeDirection.DIRECTED}
        assert orig_dir == rec_dir

    def test_roundtrip_undirected(self):
        edges = [CausalEdge("A", "B", EdgeDirection.UNDIRECTED)]
        orig = _make_graph(["A", "B"], edges)
        mat = to_adjacency_matrix(orig)
        recovered = from_adjacency_matrix(mat, orig.nodes)

        assert len(recovered.edges) == 1
        assert recovered.edges[0].direction == EdgeDirection.UNDIRECTED

    def test_non_square_matrix_raises(self):
        mat = np.array([[0, 1, 0], [0, 0, 1]])
        with pytest.raises(ValueError, match="square"):
            from_adjacency_matrix(mat, ["A", "B"])

    def test_node_count_mismatch_raises(self):
        mat = np.array([[0, 1], [0, 0]])
        with pytest.raises(ValueError, match="node_names"):
            from_adjacency_matrix(mat, ["A"])


class TestIsDAG:
    """Tests for is_dag."""

    def test_simple_dag(self):
        g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("B", "C", EdgeDirection.DIRECTED),
            ],
        )
        assert is_dag(g) is True

    def test_cycle_detected(self):
        g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("B", "C", EdgeDirection.DIRECTED),
                CausalEdge("C", "A", EdgeDirection.DIRECTED),
            ],
        )
        assert is_dag(g) is False

    def test_empty_graph_is_dag(self):
        g = _make_graph(["A", "B"], [])
        assert is_dag(g) is True

    def test_undirected_edges_ignored(self):
        """Undirected edges should not affect DAG check."""
        g = _make_graph(
            ["A", "B"],
            [CausalEdge("A", "B", EdgeDirection.UNDIRECTED)],
        )
        assert is_dag(g) is True

    def test_two_node_cycle(self):
        g = _make_graph(
            ["A", "B"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("B", "A", EdgeDirection.DIRECTED),
            ],
        )
        assert is_dag(g) is False

    def test_fork_is_dag(self):
        g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("A", "C", EdgeDirection.DIRECTED),
            ],
        )
        assert is_dag(g) is True

    def test_collider_is_dag(self):
        g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("C", "B", EdgeDirection.DIRECTED),
            ],
        )
        assert is_dag(g) is True


class TestMarkovBlanket:
    """Tests for markov_blanket."""

    def test_simple_chain(self):
        """A -> B -> C. MB(B) = {A, C}."""
        g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("B", "C", EdgeDirection.DIRECTED),
            ],
        )
        mb = markov_blanket(g, "B")
        assert mb == {"A", "C"}

    def test_fork(self):
        """B <- A -> C. MB(A) = {B, C}."""
        g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("A", "C", EdgeDirection.DIRECTED),
            ],
        )
        mb = markov_blanket(g, "A")
        assert mb == {"B", "C"}

    def test_collider(self):
        """A -> B <- C. MB(B) = {A, C}. MB(A) = {B, C} (C is spouse)."""
        g = _make_graph(
            ["A", "B", "C"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("C", "B", EdgeDirection.DIRECTED),
            ],
        )
        mb_b = markov_blanket(g, "B")
        assert mb_b == {"A", "C"}

        # A's children: {B}, B's parents: {A, C} -> spouse C
        mb_a = markov_blanket(g, "A")
        assert mb_a == {"B", "C"}

    def test_spouse_included(self):
        """A -> B <- C, B -> D.
        MB(A) = parents(B)={A}, children(B)={B}, spouses={C} = {B, C}."""
        g = _make_graph(
            ["A", "B", "C", "D"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("C", "B", EdgeDirection.DIRECTED),
                CausalEdge("B", "D", EdgeDirection.DIRECTED),
            ],
        )
        mb_a = markov_blanket(g, "A")
        # Parents of A: none, Children of A: {B}, Spouses: parents of B excluding A = {C}
        assert mb_a == {"B", "C"}

    def test_isolated_node(self):
        """Node with no edges has empty Markov blanket."""
        g = _make_graph(["A", "B", "C"], [])
        mb = markov_blanket(g, "A")
        assert mb == set()

    def test_node_not_in_graph_raises(self):
        g = _make_graph(["A", "B"], [])
        with pytest.raises(ValueError, match="not found"):
            markov_blanket(g, "Z")

    def test_complex_graph(self):
        """
             A -> B -> D
                  ^    |
             C -> |    v
                  E <- F
        """
        g = _make_graph(
            ["A", "B", "C", "D", "E", "F"],
            [
                CausalEdge("A", "B", EdgeDirection.DIRECTED),
                CausalEdge("C", "B", EdgeDirection.DIRECTED),
                CausalEdge("E", "B", EdgeDirection.DIRECTED),
                CausalEdge("B", "D", EdgeDirection.DIRECTED),
                CausalEdge("D", "F", EdgeDirection.DIRECTED),
                CausalEdge("F", "E", EdgeDirection.DIRECTED),
            ],
        )
        mb_a = markov_blanket(g, "A")
        # Children of A: {B}, Parents of B: {A, C, E} -> spouses = {C, E}
        assert mb_a == {"B", "C", "E"}

        mb_b = markov_blanket(g, "B")
        # Parents: {A, C, E}, Children: {D}, Spouses: parents of D = {B} -> exclude B, parents of E = {F}
        # Actually spouses = parents of children(B) = parents(D) = {B} -> exclude B -> {}
        # But E is also a spouse? No, E is a parent of B.
        # Spouses = parents of D excluding B = {} (B is the only parent of D)
        # Wait, D might have other parents. Let me re-check.
        # D only has B as parent. So spouses of B through D = {}.
        assert "A" in mb_b
        assert "C" in mb_b
        assert "E" in mb_b
        assert "D" in mb_b
