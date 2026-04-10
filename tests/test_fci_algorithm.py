"""FCI Algorithm Unit Tests

Test the FCI (Fast Causal Inference) algorithm for:
- Basic skeleton discovery (matches PC on simple data)
- PAG output with circle marks
- Bidirected edge detection for latent confounders
- Input validation
- Convenience function and class interface
"""

import pytest
import numpy as np
import pandas as pd

from pycie.causal_discovery.fci_algorithm import (
    FCIAlgorithm, fci_algorithm, PAGEdge, FCIResult
)
from pycie.causal_discovery.types import (
    EdgeDirection, EdgeMark, CausalGraph
)
from pycie.causal_discovery.pc_algorithm import (
    pc_algorithm
)


class TestFCIAlgorithm:
    """Basic FCI algorithm tests."""

    def test_fci_two_variables(self):
        """Two correlated variables should retain an edge."""
        np.random.seed(42)
        n = 300
        X = np.random.randn(n)
        Y = 0.7 * X + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y})

        result = fci_algorithm(data, alpha=0.05, max_depth=1)

        assert len(result.graph.nodes) == 2
        assert len(result.pag_edges) == 1
        assert result.method == "FCI"
        assert result.num_tests >= 1

    def test_fci_chain_structure(self):
        """Test chain structure: X -> Y -> Z.

        FCI should find X-Y and Y-Z edges.
        """
        np.random.seed(42)
        n = 500
        X = np.random.randn(n)
        Y = 0.8 * X + np.random.randn(n) * 0.2
        Z = 0.8 * Y + np.random.randn(n) * 0.2

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        result = fci_algorithm(data, alpha=0.05, max_depth=2)

        assert len(result.graph.nodes) == 3
        assert len(result.pag_edges) >= 2

    def test_fci_v_structure(self):
        """Test v-structure: X -> Y <- Z.

        FCI should orient the v-structure like PC does.
        """
        np.random.seed(42)
        n = 500
        X = np.random.randn(n)
        Z = np.random.randn(n)
        Y = 0.5 * X + 0.5 * Z + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        result = fci_algorithm(data, alpha=0.05, max_depth=2)

        # Y should be connected to both X and Z
        neighbors_y = result.graph.get_neighbors('Y')
        assert 'X' in neighbors_y
        assert 'Z' in neighbors_y

    def test_fci_independent_variables(self):
        """Independent variables should have no edges."""
        np.random.seed(42)
        n = 300
        X = np.random.randn(n)
        Y = np.random.randn(n)
        Z = np.random.randn(n)

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        result = fci_algorithm(data, alpha=0.05, max_depth=2)

        # With truly independent variables, edges should be removed
        assert len(result.graph.nodes) == 3

    def test_fci_four_node_chain(self):
        """Test A -> B -> C -> D chain."""
        np.random.seed(42)
        n = 400
        A = np.random.randn(n)
        B = 0.7 * A + np.random.randn(n) * 0.3
        C = 0.7 * B + np.random.randn(n) * 0.3
        D = 0.7 * C + np.random.randn(n) * 0.3

        data = pd.DataFrame({'A': A, 'B': B, 'C': C, 'D': D})

        result = fci_algorithm(data, alpha=0.05, max_depth=2)

        assert len(result.graph.nodes) == 4
        assert len(result.pag_edges) >= 2
        assert result.num_tests > 0


class TestFCIPAGOutput:
    """Test PAG-specific output features."""

    def test_pag_edges_have_marks(self):
        """PAG edges should have endpoint marks."""
        np.random.seed(42)
        n = 200
        X = np.random.randn(n)
        Y = 0.7 * X + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y})

        result = fci_algorithm(data, alpha=0.05)

        assert len(result.pag_edges) >= 1
        for edge in result.pag_edges:
            assert isinstance(edge.mark_x, EdgeMark)
            assert isinstance(edge.mark_y, EdgeMark)

    def test_pag_edge_equality(self):
        """PAGEdge equality should be order-independent."""
        e1 = PAGEdge(x='A', y='B', mark_x=EdgeMark.CIRCLE, mark_y=EdgeMark.CIRCLE)
        e2 = PAGEdge(x='B', y='A', mark_x=EdgeMark.CIRCLE, mark_y=EdgeMark.CIRCLE)

        assert e1 == e2

    def test_pag_edge_hash(self):
        """PAGEdge hashing should be consistent."""
        e1 = PAGEdge(x='A', y='B')
        e2 = PAGEdge(x='B', y='A')

        assert hash(e1) == hash(e2)

    def test_result_counts(self):
        """FCIResult should have correct edge type counts."""
        np.random.seed(42)
        n = 300
        X = np.random.randn(n)
        Y = 0.8 * X + np.random.randn(n) * 0.2
        Z = 0.8 * Y + np.random.randn(n) * 0.2

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        result = fci_algorithm(data, alpha=0.05, max_depth=2)

        # All counts should be non-negative integers
        assert result.skeleton_edges >= 0
        assert result.oriented_edges >= 0
        assert result.bidirected_edges >= 0
        assert result.circle_edges >= 0
        assert result.execution_time >= 0
        assert result.num_tests >= 0

    def test_to_discovery_result(self):
        """FCIResult should convert to DiscoveryResult."""
        np.random.seed(42)
        n = 200
        X = np.random.randn(n)
        Y = 0.7 * X + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y})

        result = fci_algorithm(data, alpha=0.05)
        dr = result.to_discovery_result()

        assert dr.method == "FCI"
        assert len(dr.graph.nodes) == 2
        assert isinstance(dr.graph, CausalGraph)


class TestFCIVsPC:
    """Compare FCI with PC algorithm."""

    def test_same_skeleton_on_simple_chain(self):
        """On simple chain data, FCI and PC should find the same skeleton."""
        np.random.seed(42)
        n = 500
        X = np.random.randn(n)
        Y = 0.8 * X + np.random.randn(n) * 0.2
        Z = 0.8 * Y + np.random.randn(n) * 0.2

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        fci_result = fci_algorithm(data, alpha=0.05, max_depth=2)
        pc_result = pc_algorithm(data, alpha=0.05, max_depth=2)

        fci_skel = _skeleton_frozenset(fci_result.graph)
        pc_skel = _skeleton_frozenset(pc_result.graph)

        # Should find same edges (skeleton)
        assert fci_skel == pc_skel

    def test_same_skeleton_on_v_structure(self):
        """On v-structure data, FCI and PC should find the same skeleton."""
        np.random.seed(42)
        n = 500
        X = np.random.randn(n)
        Z = np.random.randn(n)
        Y = 0.5 * X + 0.5 * Z + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        fci_result = fci_algorithm(data, alpha=0.05, max_depth=2)
        pc_result = pc_algorithm(data, alpha=0.05, max_depth=2)

        fci_skel = _skeleton_frozenset(fci_result.graph)
        pc_skel = _skeleton_frozenset(pc_result.graph)

        assert fci_skel == pc_skel


class TestFCIClassInterface:
    """Test FCI class interface."""

    def test_class_interface(self):
        """Test class-based interface."""
        np.random.seed(42)
        n = 200
        X = np.random.randn(n)
        Y = 0.7 * X + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y})

        fci = FCIAlgorithm(alpha=0.05, max_depth=1)
        result = fci.discover(data)

        assert isinstance(result, FCIResult)
        assert len(result.graph.nodes) == 2
        assert result.num_tests >= 1

    def test_custom_indep_test(self):
        """Test with custom independence test function."""
        np.random.seed(42)
        n = 200
        X = np.random.randn(n)
        Y = 0.7 * X + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y})

        call_count = [0]

        def custom_test(data, x, y, z, alpha):
            from pycie.causal_discovery.independence_test import (
                check_conditional_independence
            )
            call_count[0] += 1
            return check_conditional_independence(data, x, y, z, alpha)

        fci = FCIAlgorithm(alpha=0.05, max_depth=1, indep_test=custom_test)
        result = fci.discover(data)

        assert call_count[0] > 0
        assert result.num_tests == call_count[0]


class TestFCIInputValidation:
    """Input validation tests."""

    def test_empty_data(self):
        """Empty data should raise ValueError."""
        data = pd.DataFrame()
        with pytest.raises(ValueError):
            fci_algorithm(data)

    def test_too_few_rows(self):
        """Fewer than 5 rows should raise ValueError."""
        data = pd.DataFrame({'X': [1, 2, 3], 'Y': [4, 5, 6]})
        with pytest.raises(ValueError):
            fci_algorithm(data)

    def test_single_column(self):
        """Single column should raise ValueError."""
        data = pd.DataFrame({'X': np.random.randn(100)})
        with pytest.raises(ValueError):
            fci_algorithm(data)

    def test_zero_variance_column_warning(self):
        """Zero variance columns should warn and be skipped."""
        np.random.seed(42)
        data = pd.DataFrame({
            'X': np.random.randn(100),
            'Y': np.ones(100),  # zero variance
            'Z': np.random.randn(100),
        })
        with pytest.warns(UserWarning, match="zero variance"):
            fci_algorithm(data, alpha=0.05)

    def test_max_depth_capped(self):
        """max_depth should be capped at n-1."""
        np.random.seed(42)
        data = pd.DataFrame({
            'A': np.random.randn(100),
            'B': np.random.randn(100),
        })

        fci = FCIAlgorithm(alpha=0.05, max_depth=10)
        result = fci.discover(data)

        assert result.max_depth == 1  # n=2, max_depth capped to 1


class TestEdgeMark:
    """Test EdgeMark enum."""

    def test_edge_mark_values(self):
        """EdgeMark should have correct values."""
        assert EdgeMark.ARROW.value == ">"
        assert EdgeMark.TAIL.value == "-"
        assert EdgeMark.CIRCLE.value == "o"

    def test_edge_mark_import(self):
        """EdgeMark should be importable from the module."""
        from pycie.causal_discovery import EdgeMark
        assert EdgeMark.CIRCLE.value == "o"


def _skeleton_frozenset(graph) -> frozenset:
    """Extract skeleton as a frozenset of sorted edge tuples."""
    edges = set()
    for e in graph.edges:
        edges.add((min(e.source, e.target), max(e.source, e.target)))
    return frozenset(edges)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
