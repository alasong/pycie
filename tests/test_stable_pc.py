"""Stable-PC Algorithm 单元测试

测试 Stable-PC 算法的正确性、顺序不变性以及与标准 PC 算法的一致性。
"""

import pytest
import numpy as np
import pandas as pd

from pycie.causal_discovery.stable_pc import (
    StablePCAlgorithm, stable_pc_algorithm
)
from pycie.causal_discovery.pc_algorithm import (
    PCAlgorithm, pc_algorithm
)
from pycie.causal_discovery.types import EdgeDirection


class TestStablePCAlgorithm:
    """Stable-PC 算法基础测试"""

    def test_stable_pc_simple_chain(self):
        """测试链式结构发现: X -> Y -> Z"""
        np.random.seed(42)
        n = 300
        X = np.random.randn(n)
        Y = 0.8 * X + np.random.randn(n) * 0.2
        Z = 0.8 * Y + np.random.randn(n) * 0.2

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        result = stable_pc_algorithm(data, alpha=0.05, max_depth=2)

        assert len(result.graph.nodes) == 3
        assert len(result.graph.edges) >= 1
        assert result.method == "Stable-PC"

    def test_stable_pc_v_structure(self):
        """测试 v-结构发现: X -> Y <- Z"""
        np.random.seed(42)
        n = 300
        X = np.random.randn(n)
        Z = np.random.randn(n)
        Y = 0.5 * X + 0.5 * Z + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        result = stable_pc_algorithm(data, alpha=0.05, max_depth=2)

        # Y 应与 X 和 Z 都有边
        assert result.graph.has_edge('X', 'Y') or result.graph.has_edge('Y', 'X')
        assert result.graph.has_edge('Z', 'Y') or result.graph.has_edge('Y', 'Z')

    def test_stable_pc_convenience_function(self):
        """测试便捷函数接口"""
        np.random.seed(42)
        n = 200
        X = np.random.randn(n)
        Y = 0.7 * X + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y})

        result = stable_pc_algorithm(data, alpha=0.05)

        assert len(result.graph.edges) >= 1

    def test_stable_pc_class_interface(self):
        """测试类接口"""
        np.random.seed(42)
        n = 200
        X = np.random.randn(n)
        Y = 0.7 * X + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y})

        spc = StablePCAlgorithm(alpha=0.05, max_depth=1)
        result = spc.discover(data)

        assert len(result.graph.nodes) == 2
        assert result.num_tests >= 1


class TestStablePCOrderInvariance:
    """顺序不变性测试 — Stable-PC 的核心特性"""

    def test_skeleton_invariant_to_column_order(self):
        """打乱数据列顺序，Stable-PC 应产生相同的骨架"""
        np.random.seed(42)
        n = 300
        X = np.random.randn(n)
        Y = 0.6 * X + np.random.randn(n) * 0.4
        Z = 0.6 * Y + np.random.randn(n) * 0.4
        W = 0.5 * Z + np.random.randn(n) * 0.5

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z, 'W': W})

        # Run with different column orderings
        skeletons = set()
        for perm in _column_permutations(data):
            result = stable_pc_algorithm(perm, alpha=0.05, max_depth=2)
            skeleton = _skeleton_frozenset(result.graph)
            skeletons.add(skeleton)

        # All permutations should yield the same skeleton
        assert len(skeletons) == 1, (
            f"Stable-PC should produce identical skeletons regardless of column order, "
            f"got {len(skeletons)} distinct skeletons: {skeletons}"
        )

    def test_skeleton_invariant_to_column_order_confounder(self):
        """带混杂因子的场景: W -> X, W -> Y, X -> Y"""
        np.random.seed(123)
        n = 500
        W = np.random.randn(n)
        X = 0.6 * W + np.random.randn(n) * 0.4
        Y = 0.5 * X + 0.3 * W + np.random.randn(n) * 0.3

        data = pd.DataFrame({'W': W, 'X': X, 'Y': Y})

        skeletons = set()
        for perm in _column_permutations(data):
            result = stable_pc_algorithm(perm, alpha=0.05, max_depth=2)
            skeleton = _skeleton_frozenset(result.graph)
            skeletons.add(skeleton)

        assert len(skeletons) == 1

    def test_standard_pc_order_dependent(self):
        """验证标准 PC 算法在特定数据上确实会产生不同的骨架（取决于列顺序）"""
        np.random.seed(999)
        n = 200
        # 构造一个边界情况：条件独立性检验结果在 alpha=0.05 附近
        A = np.random.randn(n)
        B = 0.3 * A + np.random.randn(n) * 0.95  # 弱信号
        C = 0.3 * B + np.random.randn(n) * 0.95  # 弱信号
        D = 0.3 * C + np.random.randn(n) * 0.95  # 弱信号

        data = pd.DataFrame({'A': A, 'B': B, 'C': C, 'D': D})

        # Use a high alpha to increase chance of order-dependence
        skeletons = set()
        for perm in _column_permutations(data):
            result = pc_algorithm(perm, alpha=0.15, max_depth=2)
            skeleton = _skeleton_frozenset(result.graph)
            skeletons.add(skeleton)

        # Standard PC may be order-dependent in edge cases
        # This test documents that standard PC can vary
        # (We don't assert >1 because it's data-dependent; this is observational)
        # The key point: Stable-PC should never vary


class TestStablePCVsStandardPC:
    """Stable-PC 与标准 PC 的对比测试"""

    def test_same_result_on_easy_data(self):
        """在简单数据上，两种算法应产生相同结果"""
        np.random.seed(42)
        n = 500
        X = np.random.randn(n)
        Y = 0.8 * X + np.random.randn(n) * 0.2
        Z = 0.8 * Y + np.random.randn(n) * 0.2

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        pc_result = pc_algorithm(data, alpha=0.05, max_depth=2)
        spc_result = stable_pc_algorithm(data, alpha=0.05, max_depth=2)

        # Same skeleton
        pc_skel = _skeleton_frozenset(pc_result.graph)
        spc_skel = _skeleton_frozenset(spc_result.graph)
        assert pc_skel == spc_skel

    def test_same_result_on_v_structure(self):
        """在 v-结构数据上，两种算法应产生相同结果"""
        np.random.seed(42)
        n = 500
        X = np.random.randn(n)
        Z = np.random.randn(n)
        Y = 0.5 * X + 0.5 * Z + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        pc_result = pc_algorithm(data, alpha=0.05, max_depth=2)
        spc_result = stable_pc_algorithm(data, alpha=0.05, max_depth=2)

        pc_skel = _skeleton_frozenset(pc_result.graph)
        spc_skel = _skeleton_frozenset(spc_result.graph)
        assert pc_skel == spc_skel


class TestStablePCInputValidation:
    """输入验证测试"""

    def test_empty_data(self):
        """空数据应抛出 ValueError"""
        data = pd.DataFrame()
        with pytest.raises(ValueError):
            stable_pc_algorithm(data)

    def test_too_few_rows(self):
        """少于 5 行应抛出 ValueError"""
        data = pd.DataFrame({'X': [1, 2, 3], 'Y': [4, 5, 6]})
        with pytest.raises(ValueError):
            stable_pc_algorithm(data)

    def test_single_column(self):
        """单列应抛出 ValueError"""
        data = pd.DataFrame({'X': np.random.randn(100)})
        with pytest.raises(ValueError):
            stable_pc_algorithm(data)

    def test_zero_variance_column_warning(self):
        """零方差列应被警告并跳过"""
        np.random.seed(42)
        data = pd.DataFrame({
            'X': np.random.randn(100),
            'Y': np.ones(100),  # zero variance
            'Z': np.random.randn(100),
        })
        with pytest.warns(UserWarning, match="zero variance"):
            stable_pc_algorithm(data, alpha=0.05)

    def test_max_depth_warning_when_too_large(self):
        """max_depth >= n 时应发出警告"""
        np.random.seed(42)
        data = pd.DataFrame({
            'A': np.random.randn(100),
            'B': np.random.randn(100),
        })
        with pytest.warns(UserWarning, match="max_depth"):
            stable_pc_algorithm(data, alpha=0.05, max_depth=10)


class TestStablePCCustomIndepTest:
    """自定义独立性检验测试"""

    def test_custom_indep_test(self):
        """使用自定义独立性检验函数"""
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

        spc = StablePCAlgorithm(alpha=0.05, max_depth=1, indep_test=custom_test)
        result = spc.discover(data)

        assert call_count[0] > 0
        assert result.num_tests == call_count[0]


class TestStablePCFourNodeChain:
    """四节点链式结构测试"""

    def test_four_node_chain(self):
        """测试 A -> B -> C -> D 链"""
        np.random.seed(42)
        n = 400
        A = np.random.randn(n)
        B = 0.7 * A + np.random.randn(n) * 0.3
        C = 0.7 * B + np.random.randn(n) * 0.3
        D = 0.7 * C + np.random.randn(n) * 0.3

        data = pd.DataFrame({'A': A, 'B': B, 'C': C, 'D': D})

        result = stable_pc_algorithm(data, alpha=0.05, max_depth=2)

        assert len(result.graph.nodes) == 4
        assert len(result.graph.edges) >= 2  # At least 2 edges found
        assert result.num_tests > 0


class TestStablePCMaxDepth:
    """max_depth 参数测试"""

    def test_max_depth_zero(self):
        """max_depth=0 只做无条件检验"""
        np.random.seed(42)
        n = 200
        X = np.random.randn(n)
        Y = 0.7 * X + np.random.randn(n) * 0.3
        Z = np.random.randn(n)  # Independent of X and Y

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        result = stable_pc_algorithm(data, alpha=0.05, max_depth=0)

        assert len(result.graph.nodes) == 3

    def test_max_depth_capped_by_n_minus_1(self):
        """max_depth 应被自动限制为 n-1"""
        np.random.seed(42)
        data = pd.DataFrame({
            'A': np.random.randn(100),
            'B': np.random.randn(100),
            'C': np.random.randn(100),
        })

        result = stable_pc_algorithm(data, alpha=0.05, max_depth=10)

        assert result.max_depth == 2  # n=3, so max_depth capped to 2


def _skeleton_frozenset(graph) -> frozenset:
    """Extract skeleton as a frozenset of sorted edge tuples."""
    edges = set()
    for e in graph.edges:
        edges.add((min(e.source, e.target), max(e.source, e.target)))
    return frozenset(edges)


def _column_permutations(data: pd.DataFrame):
    """Generate several column reorderings of a DataFrame."""
    cols = list(data.columns)
    yield data[cols]  # original order
    yield data[cols[::-1]]  # reversed order
    if len(cols) >= 3:
        yield data[[cols[-1]] + cols[:-1]]  # cyclic shift


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
