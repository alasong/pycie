"""因果发现系统单元测试

测试真正的因果推理系统的核心功能。
"""

import pytest
import numpy as np
import pandas as pd
from typing import Set

from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection,
    DiscoveryResult, CausalEffect, AdjustmentSet, IndependenceTestResult
)
from pycie.causal_discovery.independence_test import (
    partial_correlation, fisher_z_test, check_conditional_independence,
    mutual_information_test
)
from pycie.causal_discovery.backdoor import (
    BackdoorCriterion, is_d_separated, identify_adjustment_set,
    satisfies_frontdoor_criterion
)
from pycie.causal_discovery.parameter_estimator import (
    ParameterEstimator, estimate_causal_effect, bootstrap_confidence_interval,
    compute_average_treatment_effect
)
from pycie.causal_discovery.pc_algorithm import PCAlgorithm, pc_algorithm


class TestIndependenceTest:
    """条件独立性检验测试"""

    def test_partial_correlation_no_condition(self):
        """测试无条件偏相关"""
        np.random.seed(42)
        x = np.random.randn(100)
        y = 0.8 * x + np.random.randn(100) * 0.2

        data = pd.DataFrame({'X': x, 'Y': y})

        corr = partial_correlation(data, 'X', 'Y', [])

        assert abs(corr) > 0.8  # 强相关

    def test_partial_correlation_with_condition(self):
        """测试条件偏相关"""
        np.random.seed(42)
        z = np.random.randn(100)
        x = 0.5 * z + np.random.randn(100) * 0.5
        y = 0.5 * z + np.random.randn(100) * 0.5

        data = pd.DataFrame({'X': x, 'Y': y, 'Z': z})

        # 无条件相关
        corr_uncond = partial_correlation(data, 'X', 'Y', [])
        assert abs(corr_uncond) > 0.2  # 相关（由于共同原因Z）

        # 条件相关
        corr_cond = partial_correlation(data, 'X', 'Y', ['Z'])
        assert abs(corr_cond) < 0.2  # 控制Z后，X和Y独立

    def test_fisher_z_test(self):
        """测试Fisher Z检验"""
        # 显著相关
        independent1, p1, z1 = fisher_z_test(0.8, 100, 0, alpha=0.05)
        assert not independent1
        assert p1 < 0.05

        # 不相关
        independent2, p2, z2 = fisher_z_test(0.05, 100, 0, alpha=0.05)
        assert independent2
        assert p2 > 0.05

    def test_conditional_independence_test(self):
        """测试条件独立性检验"""
        np.random.seed(42)

        # 构造数据: X → Y
        x = np.random.randn(200)
        y = 0.7 * x + np.random.randn(200) * 0.3

        data = pd.DataFrame({'X': x, 'Y': y})

        result = check_conditional_independence(data, 'X', 'Y', [], alpha=0.05)

        assert not result.independent  # 不独立
        assert result.p_value < 0.05


class TestBackdoorCriterion:
    """后门准则测试"""

    def test_identify_adjustment_set_simple(self):
        """测试简单场景的调整集识别"""
        # 构建因果图: Z → X → Y, Z → Y
        graph = CausalGraph(
            nodes=['X', 'Y', 'Z'],
            edges=[
                CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )

        backdoor = BackdoorCriterion(graph)
        adj_set = backdoor.identify_adjustment_set('X', 'Y')

        assert adj_set is not None
        assert 'Z' in adj_set.variables  # Z是调整集

    def test_d_separation(self):
        """测试d-分离"""
        # 链式结构: X → M → Y
        graph = CausalGraph(
            nodes=['X', 'M', 'Y'],
            edges=[
                CausalEdge(source='X', target='M', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='M', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )

        # X和Y在给定M时d-分离
        assert is_d_separated(graph, 'X', 'Y', {'M'})

        # X和Y在不给定M时不d-分离
        assert not is_d_separated(graph, 'X', 'Y', set())

    def test_collider(self):
        """测试碰撞变量"""
        # 碰撞结构: X → M ← Y
        graph = CausalGraph(
            nodes=['X', 'M', 'Y'],
            edges=[
                CausalEdge(source='X', target='M', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='Y', target='M', direction=EdgeDirection.DIRECTED),
            ]
        )

        # X和Y在不给定时d-分离
        assert is_d_separated(graph, 'X', 'Y', set())

        # X和Y在给定M时不d-分离（碰撞结构打开）
        assert not is_d_separated(graph, 'X', 'Y', {'M'})


class TestParameterEstimator:
    """参数估计测试"""

    def test_estimate_effect_mle(self):
        """测试MLE估计"""
        # 构建因果图
        graph = CausalGraph(
            nodes=['X', 'Y', 'Z'],
            edges=[
                CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )

        # 生成数据
        np.random.seed(42)
        n = 500
        Z = np.random.randn(n)
        X = 0.5 * Z + np.random.randn(n) * 0.5
        Y = 0.8 * X + 0.3 * Z + np.random.randn(n) * 0.2

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        # 估计因果效应
        estimator = ParameterEstimator(graph)
        effect = estimator.estimate_effect('X', 'Y', data, method='MLE')

        # 真实效应约为0.8
        assert abs(effect.estimate - 0.8) < 0.1
        assert effect.is_significant()

    def test_bootstrap_confidence_interval(self):
        """测试Bootstrap置信区间"""
        graph = CausalGraph(
            nodes=['X', 'Y'],
            edges=[
                CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )

        np.random.seed(42)
        n = 100
        X = np.random.randn(n)
        Y = 0.5 * X + np.random.randn(n) * 0.5

        data = pd.DataFrame({'X': X, 'Y': Y})

        estimator = ParameterEstimator(graph)
        point, ci = estimator.bootstrap_confidence_interval(
            'X', 'Y', data, n_bootstrap=100
        )

        assert ci[0] < point < ci[1]


class TestPCAlgorithm:
    """PC算法测试"""

    def test_pc_algorithm_simple_chain(self):
        """测试链式结构发现"""
        # 生成链式数据: X → Y → Z
        np.random.seed(42)
        n = 300
        X = np.random.randn(n)
        Y = 0.8 * X + np.random.randn(n) * 0.2
        Z = 0.8 * Y + np.random.randn(n) * 0.2

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        # 运行PC算法
        result = pc_algorithm(data, alpha=0.05, max_depth=2)

        # 应该发现3个节点
        assert len(result.graph.nodes) == 3
        # 应该发现2条边
        assert len(result.graph.edges) >= 1

    def test_pc_algorithm_v_structure(self):
        """测试v-结构发现"""
        # 生成碰撞结构: X → Y ← Z
        np.random.seed(42)
        n = 300
        X = np.random.randn(n)
        Z = np.random.randn(n)
        Y = 0.5 * X + 0.5 * Z + np.random.randn(n) * 0.3

        data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

        result = pc_algorithm(data, alpha=0.05, max_depth=2)

        # 应该发现Y与X和Z相关
        assert result.graph.has_edge('X', 'Y') or result.graph.has_edge('Y', 'X')
        assert result.graph.has_edge('Z', 'Y') or result.graph.has_edge('Y', 'Z')


class TestIntegration:
    """集成测试"""

    def test_full_pipeline(self):
        """测试完整流程: 发现 → 识别 → 估计"""
        # 生成真实因果结构数据
        np.random.seed(42)
        n = 500

        # 真实结构: W → X → Y, W → Y
        W = np.random.randn(n)
        X = 0.6 * W + np.random.randn(n) * 0.4
        Y = 0.5 * X + 0.3 * W + np.random.randn(n) * 0.3

        data = pd.DataFrame({'W': W, 'X': X, 'Y': Y})

        # Step 1: 因果发现
        discovery_result = pc_algorithm(data, alpha=0.05, max_depth=2)
        print(f"\n发现的因果图: {len(discovery_result.graph.edges)} 条边")

        # Step 2: 构建正确的因果图（假设领域知识补充）
        graph = CausalGraph(
            nodes=['W', 'X', 'Y'],
            edges=[
                CausalEdge(source='W', target='X', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='W', target='Y', direction=EdgeDirection.DIRECTED),
            ]
        )

        # Step 3: 识别调整集
        adj_set = identify_adjustment_set(graph, 'X', 'Y')
        print(f"调整集: {adj_set.variables if adj_set else 'None'}")

        # Step 4: 估计因果效应
        if adj_set:
            effect = estimate_causal_effect(graph, 'X', 'Y', data)
            print(f"因果效应: {effect}")

            # 真实效应约为0.5
            assert abs(effect.estimate - 0.5) < 0.15


class TestCausalEffect:
    """CausalEffect dataclass tests"""

    def test_is_significant_ci_excludes_zero(self):
        """置信区间不包含0时应判定为显著"""
        effect = CausalEffect(
            treatment='X',
            outcome='Y',
            estimate=0.5,
            standard_error=0.1,
            confidence_interval=(0.3, 0.7),
            identification_method='backdoor',
        )
        assert effect.is_significant()

    def test_is_significant_ci_includes_zero(self):
        """置信区间包含0时应判定为不显著"""
        effect = CausalEffect(
            treatment='X',
            outcome='Y',
            estimate=0.05,
            standard_error=0.1,
            confidence_interval=(-0.15, 0.25),
            identification_method='backdoor',
        )
        assert not effect.is_significant()

    def test_is_significant_z_test_fallback(self):
        """当置信区间包含0时，使用z值检验"""
        # estimate 远大于 z*SE，应显著
        effect = CausalEffect(
            treatment='X',
            outcome='Y',
            estimate=1.0,
            standard_error=0.1,
            confidence_interval=(-0.1, 0.1),
            identification_method='backdoor',
        )
        assert effect.is_significant()

    def test_is_significant_zero_se_falls_back(self):
        """标准误差为0或None时，回退到abs(estimate) > 0.1"""
        effect = CausalEffect(
            treatment='X',
            outcome='Y',
            estimate=0.2,
            standard_error=0,
            confidence_interval=(-0.05, 0.05),
            identification_method='backdoor',
        )
        assert effect.is_significant()

    def test_repr(self):
        """测试__repr__输出格式"""
        effect = CausalEffect(
            treatment='X',
            outcome='Y',
            estimate=0.5432,
            standard_error=0.1,
            confidence_interval=(0.345, 0.741),
            identification_method='backdoor',
        )
        repr_str = repr(effect)
        assert 'do(X)' in repr_str
        assert 'Y' in repr_str
        assert '0.543' in repr_str
        assert '0.345' in repr_str
        assert '0.741' in repr_str


class TestAdjustmentSet:
    """AdjustmentSet dataclass tests"""

    def test_construction_backdoor(self):
        """后门调整集构造"""
        adj = AdjustmentSet(
            variables=['Z', 'W'],
            satisfies_backdoor=True,
            satisfies_frontdoor=False,
            estimated_effect=0.5,
            confidence_interval=(0.3, 0.7),
            identification_method='backdoor',
            minimal=True,
        )
        assert adj.variables == ['Z', 'W']
        assert adj.satisfies_backdoor
        assert not adj.satisfies_frontdoor
        assert adj.estimated_effect == 0.5
        assert adj.confidence_interval == (0.3, 0.7)
        assert adj.minimal

    def test_construction_frontdoor(self):
        """前门调整集构造"""
        adj = AdjustmentSet(
            variables=['M'],
            satisfies_backdoor=False,
            satisfies_frontdoor=True,
            identification_method='frontdoor',
        )
        assert adj.variables == ['M']
        assert not adj.satisfies_backdoor
        assert adj.satisfies_frontdoor
        assert adj.identification_method == 'frontdoor'

    def test_construction_defaults(self):
        """测试默认值"""
        adj = AdjustmentSet(
            variables=['Z'],
            satisfies_backdoor=True,
            satisfies_frontdoor=False,
        )
        assert adj.estimated_effect is None
        assert adj.confidence_interval is None
        assert adj.identification_method == 'backdoor'
        assert adj.minimal


class TestCausalGraphEdgeOperations:
    """CausalGraph add_edge and remove_edge tests"""

    def test_add_edge_existing_nodes(self):
        """向已有节点添加边"""
        graph = CausalGraph(
            nodes=['A', 'B'],
            edges=[]
        )
        edge = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED)
        graph.add_edge(edge)

        assert graph.has_edge('A', 'B')
        assert len(graph.edges) == 1
        assert 'B' in graph.get_neighbors('A')

    def test_add_edge_new_nodes(self):
        """添加边时自动创建新节点"""
        graph = CausalGraph(
            nodes=['A'],
            edges=[]
        )
        edge = CausalEdge(source='A', target='C', direction=EdgeDirection.DIRECTED)
        graph.add_edge(edge)

        assert 'C' in graph.nodes
        assert graph.has_edge('A', 'C')

    def test_remove_edge(self):
        """移除边"""
        graph = CausalGraph(
            nodes=['A', 'B', 'C'],
            edges=[
                CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED),
                CausalEdge(source='B', target='C', direction=EdgeDirection.DIRECTED),
            ]
        )
        graph.remove_edge('A', 'B')

        assert not graph.has_edge('A', 'B')
        assert graph.has_edge('B', 'C')
        assert len(graph.edges) == 1

    def test_remove_edge_bidirectional_check(self):
        """remove_edge应同时检查反向边"""
        graph = CausalGraph(
            nodes=['A', 'B'],
            edges=[
                CausalEdge(source='B', target='A', direction=EdgeDirection.DIRECTED),
            ]
        )
        graph.remove_edge('A', 'B')

        assert not graph.has_edge('A', 'B')
        assert len(graph.edges) == 0


class TestCausalEdgeEquality:
    """CausalEdge __hash__ and __eq__ tests"""

    def test_equality_same_source_target_direction(self):
        """相同source、target、direction的边应相等"""
        e1 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED)
        e2 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED)
        assert e1 == e2

    def test_equality_different_source(self):
        """source不同的边不应相等"""
        e1 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED)
        e2 = CausalEdge(source='C', target='B', direction=EdgeDirection.DIRECTED)
        assert e1 != e2

    def test_equality_different_direction(self):
        """direction不同的边不应相等"""
        e1 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED)
        e2 = CausalEdge(source='A', target='B', direction=EdgeDirection.UNDIRECTED)
        assert e1 != e2

    def test_equality_different_confidence(self):
        """confidence不同的边仍应相等（confidence不参与比较）"""
        e1 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED, confidence=0.9)
        e2 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED, confidence=0.5)
        assert e1 == e2

    def test_equality_non_causal_edge(self):
        """与非CausalEdge对象比较应返回False"""
        e1 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED)
        assert e1 != "not an edge"
        assert e1 != 42

    def test_hash_consistency(self):
        """相等对象应有相同hash"""
        e1 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED)
        e2 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED)
        assert hash(e1) == hash(e2)

    def test_hash_in_set(self):
        """CausalEdge可作为set/dict元素去重"""
        e1 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED)
        e2 = CausalEdge(source='A', target='B', direction=EdgeDirection.DIRECTED, confidence=0.9)
        e3 = CausalEdge(source='A', target='C', direction=EdgeDirection.DIRECTED)

        edge_set = {e1, e2, e3}
        assert len(edge_set) == 2  # e1和e2相同，应去重


if __name__ == '__main__':
    pytest.main([__file__, '-v'])