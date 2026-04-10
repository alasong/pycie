"""Benchmark tests for causal discovery algorithms on known ground truth DAGs.

These tests compare PC, Stable-PC, and FCI algorithms against known ground truth
graphs generated via generate_linear_data, validating structural recovery quality
using SHD, skeleton precision/recall, and edge F1 metrics.
"""

import numpy as np
import pandas as pd
import pytest

from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection, EdgeMark,
)
from pycie.causal_discovery.pc_algorithm import (
    PCAlgorithm, pc_algorithm,
)
from pycie.causal_discovery.stable_pc import (
    StablePCAlgorithm, stable_pc_algorithm,
)
from pycie.causal_discovery.fci_algorithm import (
    FCIAlgorithm, PAGEdge,
)
from pycie.causal_discovery.graph_utils import (
    compute_shd,
    compute_skeleton_precision_recall,
    compute_edge_f1,
)
from pycie.causal_discovery.data_generators import (
    generate_linear_data,
)
from pycie.causal_discovery.independence_test import (
    check_conditional_independence,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chain_data(n: int, seed: int = 42) -> tuple[pd.DataFrame, CausalGraph]:
    """X -> Y -> Z with linear Gaussian SCM."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal(n)
    Y = 0.8 * X + 0.2 * rng.standard_normal(n)
    Z = 0.8 * Y + 0.2 * rng.standard_normal(n)
    data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})
    true_graph = CausalGraph(
        nodes=['X', 'Y', 'Z'],
        edges=[
            CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Y', target='Z', direction=EdgeDirection.DIRECTED),
        ],
    )
    return data, true_graph


def _make_confounder_data(n: int, seed: int = 42) -> tuple[pd.DataFrame, CausalGraph]:
    """Z -> X, Z -> Y, X -> Y (confounded triangle)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n)
    X = 0.6 * Z + 0.4 * rng.standard_normal(n)
    Y = 0.5 * X + 0.4 * Z + 0.3 * rng.standard_normal(n)
    data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})
    true_graph = CausalGraph(
        nodes=['X', 'Y', 'Z'],
        edges=[
            CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
        ],
    )
    return data, true_graph


def _make_vstructure_data(n: int, seed: int = 42) -> tuple[pd.DataFrame, CausalGraph]:
    """X -> Z <- Y (v-structure / collider)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal(n)
    Y = rng.standard_normal(n)
    Z = 0.5 * X + 0.5 * Y + 0.3 * rng.standard_normal(n)
    data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})
    true_graph = CausalGraph(
        nodes=['X', 'Y', 'Z'],
        edges=[
            CausalEdge(source='X', target='Z', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Y', target='Z', direction=EdgeDirection.DIRECTED),
        ],
    )
    return data, true_graph


def _make_10var_dag(seed: int = 42) -> tuple[pd.DataFrame, CausalGraph]:
    """A 10-variable sparse DAG for stress testing."""
    rng = np.random.default_rng(seed)

    # Define a DAG: 0 -> 1 -> 2 -> 3, 0 -> 4 -> 5, 1 -> 6, 4 -> 7 -> 8, 6 -> 9
    # Node names V0..V9
    names = [f'V{i}' for i in range(10)]
    edges_list = [
        ('V0', 'V1'), ('V1', 'V2'), ('V2', 'V3'),
        ('V0', 'V4'), ('V4', 'V5'),
        ('V1', 'V6'),
        ('V4', 'V7'), ('V7', 'V8'),
        ('V6', 'V9'),
    ]
    effects = {}
    true_graph = CausalGraph(nodes=names, edges=[])
    for src, tgt in edges_list:
        true_graph.add_edge(CausalEdge(source=src, target=tgt, direction=EdgeDirection.DIRECTED))
        effects[(src, tgt)] = 0.7

    n = 1000
    data = generate_linear_data(n, true_graph, effects=effects, noise_std=0.3, seed=seed)
    return data, true_graph


# ---------------------------------------------------------------------------
# 1. Test PC on chain DAG: SHD decreases with sample size
# ---------------------------------------------------------------------------

class TestPCChainDAG:
    """PC algorithm on X -> Y -> Z chain."""

    @pytest.mark.parametrize("n", [100, 300, 500])
    def test_pc_chain_shd_decreases_with_n(self, n):
        """SHD should generally decrease as sample size increases."""
        data, true_graph = _make_chain_data(n=n, seed=42)
        result = pc_algorithm(data, alpha=0.05, max_depth=2)
        shd = compute_shd(true_graph, result.graph)
        # At minimum, the algorithm should recover most edges
        # SHD should be small for a 3-node graph (max possible ~2)
        assert shd <= 2, f"SHD={shd} at n={n} is too high for a simple chain"

    def test_pc_chain_shd_monotonic_trend(self):
        """Verify SHD at n=500 is no worse than at n=100 (on average with fixed seed)."""
        shds = {}
        for n in [100, 300, 500]:
            data, true_graph = _make_chain_data(n=n, seed=42)
            result = pc_algorithm(data, alpha=0.05, max_depth=2)
            shds[n] = compute_shd(true_graph, result.graph)

        # n=500 should have SHD <= n=100's SHD (same seed, more data)
        assert shds[500] <= shds[100], (
            f"SHD did not improve with more data: n=100 -> {shds[100]}, "
            f"n=500 -> {shds[500]}"
        )


# ---------------------------------------------------------------------------
# 2. Test PC on confounder DAG: all 3 edges recovered
# ---------------------------------------------------------------------------

class TestPCConfounderDAG:
    """PC algorithm on Z -> X, Z -> Y, X -> Y."""

    def test_pc_confounder_all_edges_recovered(self):
        """All 3 true edges should appear in the skeleton."""
        data, true_graph = _make_confounder_data(n=500, seed=42)
        result = pc_algorithm(data, alpha=0.05, max_depth=2)

        # Check skeleton recall = 1.0 (all true edges found)
        precision, recall = compute_skeleton_precision_recall(true_graph, result.graph)
        assert recall == 1.0, f"Skeleton recall={recall}; missing true edges"

    def test_pc_confounder_low_extra_edges(self):
        """No spurious edges should be present."""
        data, true_graph = _make_confounder_data(n=500, seed=42)
        result = pc_algorithm(data, alpha=0.05, max_depth=2)

        precision, _ = compute_skeleton_precision_recall(true_graph, result.graph)
        # Allow some tolerance due to finite sample noise
        assert precision >= 0.75, f"Skeleton precision={precision}; too many spurious edges"


# ---------------------------------------------------------------------------
# 3. Test PC on v-structure: X -> Z <- Y
# ---------------------------------------------------------------------------

class TestPCVStructure:
    """PC algorithm on X -> Z <- Y collider."""

    def test_pc_vstructure_skeleton(self):
        """Skeleton should contain X-Z and Y-Z but NOT X-Y."""
        data, true_graph = _make_vstructure_data(n=500, seed=42)
        result = pc_algorithm(data, alpha=0.05, max_depth=2)

        assert result.graph.has_edge('X', 'Z'), "Missing X-Z edge in v-structure"
        assert result.graph.has_edge('Y', 'Z'), "Missing Y-Z edge in v-structure"
        assert not result.graph.has_edge('X', 'Y'), "Spurious X-Y edge in v-structure"

    def test_pc_vstructure_direction_detected(self):
        """Both edges into Z should be directed (v-structure orientation)."""
        data, true_graph = _make_vstructure_data(n=500, seed=42)
        result = pc_algorithm(data, alpha=0.05, max_depth=2)

        edge_xz = result.graph.get_edge('X', 'Z')
        edge_yz = result.graph.get_edge('Y', 'Z')

        assert edge_xz is not None and edge_xz.direction == EdgeDirection.DIRECTED, (
            f"X-Z not directed: {edge_xz}"
        )
        assert edge_yz is not None and edge_yz.direction == EdgeDirection.DIRECTED, (
            f"Y-Z not directed: {edge_yz}"
        )


# ---------------------------------------------------------------------------
# 4. Test Stable-PC order invariance
# ---------------------------------------------------------------------------

class TestStablePCOrderInvariance:
    """Stable-PC should produce the same skeleton regardless of column order."""

    def _shuffled_data(self, data: pd.DataFrame, seed: int) -> pd.DataFrame:
        """Return a copy of data with columns shuffled."""
        rng = np.random.default_rng(seed)
        cols = list(data.columns)
        rng.shuffle(cols)
        return data[cols]

    def test_stable_pc_same_skeleton_after_shuffle(self):
        """Skeleton edge set should be identical under column permutation."""
        data, _ = _make_confounder_data(n=500, seed=42)

        spc = StablePCAlgorithm(alpha=0.05, max_depth=2)
        result1 = spc.discover(data)

        spc2 = StablePCAlgorithm(alpha=0.05, max_depth=2)
        data_shuffled = self._shuffled_data(data, seed=99)
        result2 = spc2.discover(data_shuffled)

        skel1 = {frozenset((e.source, e.target)) for e in result1.graph.edges}
        skel2 = {frozenset((e.source, e.target)) for e in result2.graph.edges}

        assert skel1 == skel2, (
            f"Stable-PC skeletons differ after shuffle:\n"
            f"  original:  {skel1}\n"
            f"  shuffled:  {skel2}"
        )

    def test_stable_pc_consistent_edges(self):
        """Stable-PC should find exactly the 3 confounder edges."""
        data, _ = _make_confounder_data(n=500, seed=42)
        spc = StablePCAlgorithm(alpha=0.05, max_depth=2)
        result = spc.discover(data)

        # Should have exactly 3 skeleton edges (Z-X, Z-Y, X-Y)
        assert len(result.graph.edges) == 3, (
            f"Expected 3 edges, got {len(result.graph.edges)}: "
            f"{[(e.source, e.target) for e in result.graph.edges]}"
        )


# ---------------------------------------------------------------------------
# 5. Test FCI on chain DAG: PAG marks on uncertain edges
# ---------------------------------------------------------------------------

class TestFCIChainDAG:
    """FCI on X -> Y -> Z chain; PAG should have circle marks on uncertain endpoints."""

    def test_fci_chain_skeleton(self):
        """FCI should recover the chain skeleton (X-Y, Y-Z)."""
        data, true_graph = _make_chain_data(n=500, seed=42)
        fci = FCIAlgorithm(alpha=0.05, max_depth=2)
        result = fci.discover(data)

        # The result.graph is a CausalGraph approximation
        assert result.graph.has_edge('X', 'Y') or result.graph.has_edge('Y', 'X'), (
            "Missing X-Y edge in FCI result"
        )
        assert result.graph.has_edge('Y', 'Z') or result.graph.has_edge('Z', 'Y'), (
            "Missing Y-Z edge in FCI result"
        )

    def test_fci_chain_pag_has_circle_marks(self):
        """PAG edges should include circle marks for uncertain orientations."""
        data, _ = _make_chain_data(n=500, seed=42)
        fci = FCIAlgorithm(alpha=0.05, max_depth=2)
        result = fci.discover(data)

        # At least one PAG edge should have a CIRCLE mark
        has_circle = any(
            pe.mark_x == EdgeMark.CIRCLE or pe.mark_y == EdgeMark.CIRCLE
            for pe in result.pag_edges
        )
        assert has_circle, (
            "FCI PAG should have circle marks on uncertain edges; "
            f"pag_edges marks: {[(pe.mark_x.value, pe.mark_y.value) for pe in result.pag_edges]}"
        )

    def test_fci_no_bidirected_edges_without_latent(self):
        """FCI should NOT produce bidirected edges when no latent confounder exists."""
        data, _ = _make_chain_data(n=500, seed=42)
        fci = FCIAlgorithm(alpha=0.05, max_depth=2)
        result = fci.discover(data)

        bidirected = [
            pe for pe in result.pag_edges
            if pe.mark_x == EdgeMark.ARROW and pe.mark_y == EdgeMark.ARROW
        ]
        assert len(bidirected) == 0, (
            f"Unexpected bidirected edges (latent confounder false positive): {bidirected}"
        )


# ---------------------------------------------------------------------------
# 6. Test edge F1 score computation on known vs estimated graphs
# ---------------------------------------------------------------------------

class TestEdgeF1Computation:
    """Verify compute_edge_f1 behaves correctly in known scenarios."""

    def test_edge_f1_perfect_match(self):
        """F1 = 1.0 when estimated graph matches true graph exactly."""
        graph = CausalGraph(
            nodes=['A', 'B', 'C'],
            edges=[
                CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='B', target='C', direction=EdgeDirection.DIRECTED),
            ],
        )
        assert compute_edge_f1(graph, graph) == 1.0

    def test_edge_f1_no_edges(self):
        """F1 = 0.0 when estimated graph has no edges."""
        true_graph = CausalGraph(
            nodes=['A', 'B'],
            edges=[
                CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED),
            ],
        )
        est_graph = CausalGraph(nodes=['A', 'B'], edges=[])
        assert compute_edge_f1(true_graph, est_graph) == 0.0

    def test_edge_f1_reversed_edge(self):
        """F1 = 0.0 when direction is completely reversed."""
        true_graph = CausalGraph(
            nodes=['A', 'B'],
            edges=[
                CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED),
            ],
        )
        est_graph = CausalGraph(
            nodes=['A', 'B'],
            edges=[
                CausalEdge(source='B', target='A', direction=EdgeDirection.DIRECTED),
            ],
        )
        # Same skeleton but wrong direction -> 0 directed TP
        f1 = compute_edge_f1(true_graph, est_graph)
        assert f1 == 0.0

    def test_edge_f1_partial_match(self):
        """F1 in (0, 1) when some edges match and some don't."""
        true_graph = CausalGraph(
            nodes=['A', 'B', 'C'],
            edges=[
                CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='B', target='C', direction=EdgeDirection.DIRECTED),
            ],
        )
        est_graph = CausalGraph(
            nodes=['A', 'B', 'C'],
            edges=[
                CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='A', target='C', direction=EdgeDirection.DIRECTED),
            ],
        )
        f1 = compute_edge_f1(true_graph, est_graph)
        # 1 TP out of 2 estimated, 1 TP out of 2 true -> P=0.5, R=0.5, F1=0.5
        assert 0.45 < f1 < 0.55, f"Expected F1 ~0.5, got {f1}"

    def test_edge_f1_on_pc_output(self):
        """Edge F1 is 0 for pure-chain PC output because all edges remain undirected."""
        data, true_graph = _make_chain_data(n=300, seed=42)
        result = pc_algorithm(data, alpha=0.05, max_depth=2)
        # PC returns a CPDAG; without v-structures, all edges stay undirected
        f1 = compute_edge_f1(true_graph, result.graph)
        # F1 on directed edges is 0 because estimated graph has no directed edges
        assert f1 == 0.0
        # But skeleton recall should be perfect
        _, recall = compute_skeleton_precision_recall(true_graph, result.graph)
        assert recall == 1.0, "Skeleton should be perfectly recovered for the chain"


# ---------------------------------------------------------------------------
# 7. Stress test: PC on 10-variable graph with n=1000
# ---------------------------------------------------------------------------

class TestPCStress10Variables:
    """PC on a 10-variable DAG with 1000 samples."""

    def test_pc_10var_runs_and_shd_bounded(self):
        """PC should complete and recover most edges on a 10-var sparse DAG."""
        data, true_graph = _make_10var_dag(seed=42)
        pc = PCAlgorithm(alpha=0.05, max_depth=3)
        result = pc.discover(data)

        # Should have found all 10 nodes
        assert set(result.graph.nodes) == set(true_graph.nodes)

        # SHD should be bounded (not all edges wrong)
        shd = compute_shd(true_graph, result.graph)
        # 10 edges true, max SHD could be ~20 for a 10-node graph
        assert shd < 10, f"SHD={shd} is too high for 10-var DAG with n=1000"

    def test_pc_10var_skeleton_recall(self):
        """Skeleton recall should be high for large sample."""
        data, true_graph = _make_10var_dag(seed=42)
        result = pc_algorithm(data, alpha=0.05, max_depth=3)

        _, recall = compute_skeleton_precision_recall(true_graph, result.graph)
        assert recall >= 0.7, f"Skeleton recall={recall}; missing many true edges"

    def test_pc_10var_edge_f1(self):
        """Edge F1 on directed edges is 0 for sparse DAG without v-structures.

        The 10-var DAG has no colliders, so PC leaves all edges undirected.
        This test verifies that skeleton recovery is still high-quality.
        """
        data, true_graph = _make_10var_dag(seed=42)
        result = pc_algorithm(data, alpha=0.05, max_depth=3)

        # Directed F1 is 0 because no edges get oriented (no v-structures)
        f1 = compute_edge_f1(true_graph, result.graph)
        assert f1 == 0.0, f"Expected F1=0 (no directed edges without colliders), got {f1}"

        # Skeleton recall should be very high with n=1000
        _, recall = compute_skeleton_precision_recall(true_graph, result.graph)
        assert recall >= 0.9, f"Skeleton recall={recall} should be high with n=1000"
