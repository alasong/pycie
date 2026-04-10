# CIE v0.2 算法架构设计

> 生成时间: 2026-04-09 | 分析框架: MECE + 第一性原理 | 目标版本: 0.2.0

---

## 0. 设计原则

1. **向后兼容**: 所有 v0.1 API 必须保持不变，v0.2 以增量方式添加
2. **模块正交**: 每个新算法独立为模块，通过统一接口集成
3. **依赖最小**: 不引入新第三方库（保持 numpy/scipy/sklearn 栈）
4. **测试先行**: 每个算法必须有基于已知 DAG 的 synthetic benchmark

---

## 1. 目标目录结构（v0.2 最终态）

```
src/pycie/
├── __init__.py                          # 更新: 导出所有新增接口
│
├── causal_discovery/
│   ├── __init__.py                      # 更新: 补充新算法导出
│   ├── types.py                         # 扩展: PAG, PartialAncestralGraph 类型
│   ├── independence_test.py             # 扩展: 新增 kernel_ci, hsic
│   ├── pc_algorithm.py                  # 修改: 添加 stable-PC 实现
│   ├── stable_pc.py                     # 新增: stable-PC 核心实现
│   ├── meek_rules.py                    # 新增: 完整 4 条 Meek 规则
│   ├── fci/                             # 新增: FCI 算法子模块
│   │   ├── __init__.py
│   │   ├── pag_types.py                 # PAG 相关类型（含箭头标记）
│   │   ├── fci_algorithm.py             # FCI 骨架发现 + 方向规则
│   │   └── sep_set_finder.py            # FCI 分离集搜索器
│   ├── parameter_estimator.py           # 扩展: 前门效应估计
│   └── backdoor.py                      # 扩展: 前门准则完整实现
│
├── causal_reasoning/
│   ├── __init__.py                      # 更新
│   └── (现有文件保持不变)
│
├── validation/                          # 新增: refute 验证模块
│   ├── __init__.py
│   ├── refute.py                        # Placebo / Random Common Cause / Subset
│   ├── sensitivity.py                   # 敏感性分析
│   └── data_generators.py               # Benchmark 数据生成器
│
└── scm/                                 # 新增: 结构因果模型子模块
    ├── __init__.py
    ├── structural_model.py              # SCM 完整实现（反事实 Abduction）
    ├── mechanisms.py                    # 线性/非线性结构方程
    └── counterfactual.py                # 反事实三步算法正确实现
```

---

## 2. 各算法详细设计

### 2.1 stable-PC（消除顺序敏感性）

**问题**: v0.1 PC 算法的骨架发现阶段，边被删除的顺序影响最终的 skeleton 和 sep-sets。

**解决方案**: stable-PC 分两阶段执行 -- "选择阶段" (selection) 一次性收集所有条件集，然后 "移除阶段" (removal) 批量删除边。

**文件**: `src/pycie/causal_discovery/stable_pc.py`

**核心接口**:

```python
class StablePCAlgorithm:
    """Order-invariant PC algorithm (Colombo & Maathuis, 2014)

    两阶段策略:
    1. Selection phase: 对每对邻接变量 (X,Y)，确定使其独立的条件集 S_XY
    2. Removal phase: 基于收集的所有 S_XY 一次性移除边
    保证: 无论变量处理顺序，输出相同 skeleton
    """

    def __init__(
        self,
        alpha: float = 0.05,
        max_depth: int = 3,
        indep_test: Optional[Callable] = None,
    ): ...

    def discover(self, data: pd.DataFrame) -> DiscoveryResult:
        """执行 stable-PC，返回 DiscoveryResult"""
        ...

    def _selection_phase(
        self, data: pd.DataFrame, variables: List[str]
    ) -> Tuple[CausalGraph, Dict[Tuple[str,str], Set[str]]]:
        """收集所有分离集但不删除边，返回 (skeleton, sep_sets)"""
        ...

    def _removal_phase(
        self, skeleton: CausalGraph,
        sep_sets: Dict[Tuple[str,str], Set[str]]
    ) -> CausalGraph:
        """基于 sep_sets 批量移除边"""
        ...
```

**与现有代码集成**:
- `stable_pc.py` 中的方向确定 (`_orient_edges`) 和传播 (`_propagate_orientations`) 直接复用 `PCAlgorithm` 的对应方法
- 在 `PCAlgorithm` 类上增加 `stable: bool = False` 参数，当 `stable=True` 时内部委托 `StablePCAlgorithm`
- 便捷函数 `stable_pc_algorithm()` 新增到 `pc_algorithm.py` 模块底部

**测试策略**:
| 测试 | Benchmark 数据 | 验证内容 |
|------|---------------|---------|
| 顺序不变性 | 4 变量链 X→Y→Z→W (n=500) | 随机排列列顺序 10 次，skeleton 必须相同 |
| 正确性 | 同 v0.1 PC 测试数据 | skeleton SHD (Structural Hamming Distance) ≤ 1 |
| 性能 | 8 变量随机 DAG (n=1000) | 检验次数 vs 原始 PC（可能更多但可接受） |

**预估代码量**: ~280 行（含测试 ~150 行）

---

### 2.2 FCI 算法（处理隐变量）

**问题**: 现有 PC 算法假设因果充分性 (causal sufficiency)，实际中存在未观测混杂变量。

**解决方案**: FCI (Fast Causal Inference) 算法，输出 Partial Ancestral Graph (PAG)，用三种箭头标记表示不确定性:
- `o--`: 可能 tail 或 arrow
- `-->`: 确定 arrow（因果方向）
- `<->`: 双向（存在隐变量混杂）

**文件**:
- `src/pycie/causal_discovery/fci/pag_types.py`
- `src/pycie/causal_discovery/fci/fci_algorithm.py`
- `src/pycie/causal_discovery/fci/sep_set_finder.py`

**核心接口**:

```python
# fci/pag_types.py

class PAGEdgeMark(Enum):
    TAIL = "-"      # 确定因果
    ARROW = ">"     # 确定被因果
    CIRCLE = "o"    # 不确定

@dataclass
class PAGEdge:
    source: str
    target: str
    source_mark: PAGEdgeMark  # source 端的标记
    target_mark: PAGEdgeMark  # target 端的标记
    confidence: float = 1.0

    def is_visible_from(self, node: str) -> PAGEdgeMark:
        """获取 node 端的箭头标记"""
        ...

@dataclass
class PartialAncestralGraph:
    """部分祖先图 (PAG)"""
    nodes: List[str]
    edges: List[PAGEdge]

    def get_possible_ancestors(self, node: str) -> Set[str]:
        """获取 node 的可能祖先集"""
        ...

    def get_possible_spouses(self, node: str) -> Set[str]:
        """获取 node 的可能配偶集"""
        ...

# fci/fci_algorithm.py

class FCICollectionStrategy(Enum):
    FAST = "fast"       # 快速策略: 最小条件集
    ANY = "any"         # 任意有效条件集

class FCICollectionPhase(Enum):
    SKELETON = "skeleton"       # 仅骨架
    FULL = "full"              # 完整 FCI（含方向规则）

class FCIALgorithm:
    """Fast Causal Inference algorithm (Spirtes et al., 2000)

    处理隐变量的因果发现算法。
    输出 PAG (Partial Ancestral Graph)。

    阶段:
    1. 骨架发现 (Skeleton Phase): 基于条件独立性移除边
    2. 方向确定 (Orientation Phase): FCI 特有规则 (R0-R10)
       - R0: v-结构识别
       - R1-R4: 与 Meek 规则对应
       - R5-R7: 双向/不确定箭头规则
       - R8-R10: 额外定向规则
    """

    def __init__(
        self,
        alpha: float = 0.05,
        max_depth: int = 3,
        indep_test: Optional[Callable] = None,
        strategy: FCICollectionStrategy = FCICollectionStrategy.FAST,
    ): ...

    def discover(self, data: pd.DataFrame) -> Dict[str, Any]:
        """执行 FCI，返回 {'pag': PartialAncestralGraph, 'sep_sets': ...}"""
        ...

    def _skeleton_phase(self, data: pd.DataFrame, variables: List[str]) -> \
            Tuple[CausalGraph, Dict[Tuple[str,str], Set[str]]]:
        """FCI 骨架发现: 使用 Possible-D-SEP 扩大条件集"""
        ...

    def _orientation_phase(self, pag: CausalGraph, sep_sets: Dict) -> PartialAncestralGraph:
        """应用 FCI 规则 R0-R10 定向"""
        ...

    def _rule_r0(self, pag, sep_sets): ...  # v-结构
    def _rule_r1(self, pag): ...            # 传播: if A *-> B o-o C and A,C non-adj => A *-> B -> C
    def _rule_r2(self, pag): ...            # 三角形: if A *-> B -> C and A *-> C => A *-> C (强化)
    # ... R3-R10

    def find_possible_dsep(
        self, x: str, y: str, max_depth: int
    ) -> List[Set[str]]:
        """FCI 特有: 寻找可能的 d-分离集
        候选条件集不仅限于邻居，而是 Possible-D-SEP 集合"""
        ...
```

**与现有代码集成**:
- 复用 `independence_test.py` 中的独立性检验（含即将加入的 kernel CI）
- 新增 `EdgeMark` 类型到 `types.py`，或在 `fci/pag_types.py` 独立定义（推荐后者避免污染通用类型）
- `causal_discovery/__init__.py` 增加 `FCIALgorithm` 导出
- 新增 `partial_ancestral_graph()` 便捷函数

**测试策略**:
| 测试 | Benchmark 数据 | 验证内容 |
|------|---------------|---------|
| 隐变量检测 | X ← U(隐) → Y, X→Z→Y (n=1000) | PAG 中 X<->Y 边应出现（双向箭头表隐混杂） |
| 已知 PAG 恢复 | 3 变量 fork + collider (n=500) | 箭头标记与理论一致 |
| 与 PC 比较 | 因果充分性满足时 (n=500) | PAG 的 skeleton 应与 PC skeleton 一致 |

**预估代码量**: ~550 行（含测试 ~200 行）

---

### 2.3 Kernel CI / HSIC（非线性独立性检验）

**问题**: 现有 `check_conditional_independence` 仅支持线性（偏相关），对非线性关系失效。

**解决方案**: 实现核独立性检验 (KCI) 和 Hilbert-Schmidt Independence Criterion (HSIC)。

**文件**: 扩展现有 `src/pycie/causal_discovery/independence_test.py`

**核心接口** (添加到现有文件):

```python
def rbf_kernel(X: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
    """RBF (高斯) 核矩阵

    K(x, x') = exp(-gamma * ||x - x'||^2)

    Args:
        X: 数据矩阵 (n_samples, n_features)
        gamma: 带宽参数，None 时使用启发式 1 / n_features

    Returns:
        核矩阵 (n_samples, n_samples)
    """
    ...

def hsic_test(
    data: pd.DataFrame,
    x: str,
    y: str,
    alpha: float = 0.05,
    kernel_x: Optional[Callable] = None,
    kernel_y: Optional[Callable] = None,
    n_bootstrap: int = 100,
) -> IndependenceTestResult:
    """HSIC 独立性检验 (非线性)

    HSIC(X, Y) = || E[k(X,·) l(Y,·)] - E[k(X,·)] E[l(Y,·)] ||_HS

    零假设: X ⊥⊥ Y
    使用 Gamma 分布近似或 Bootstrap 计算 p 值。

    Args:
        data: 数据
        x, y: 变量名
        alpha: 显著性水平
        kernel_x, kernel_y: 核函数，默认 RBF
        n_bootstrap: Bootstrap 次数（p 值计算）

    Returns:
        IndependenceTestResult
    """
    ...

def kernel_ci_test(
    data: pd.DataFrame,
    x: str,
    y: str,
    z: List[str],
    alpha: float = 0.05,
    kernel: Optional[Callable] = None,
    gamma: Optional[float] = None,
    n_bootstrap: int = 100,
) -> IndependenceTestResult:
    """核条件独立性检验 (KCI)

    使用核回归残差的 HSIC 检验条件独立性 X ⊥⊥ Y | Z。

    算法:
    1. 用 Z 对 X 做核回归，得残差 r_X
    2. 用 Z 对 Y 做核回归，得残差 r_Y
    3. 检验 HSIC(r_X, r_Y) ≈ 0

    Args:
        data: 数据
        x, y, z: 变量
        alpha: 显著性水平
        kernel: 核函数
        gamma: RBF 带宽
        n_bootstrap: Bootstrap 次数

    Returns:
        IndependenceTestResult
    """
    ...

def kernel_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    kernel: Optional[Callable] = None,
    gamma: Optional[float] = None,
    regularization: float = 1e-6,
) -> np.ndarray:
    """核岭回归预测

    f(x) = K(x, X_train) (K + λI)^{-1} y

    Args:
        X_train: 训练输入
        y_train: 训练输出
        X_test: 测试输入
        kernel: 核函数
        gamma: RBF 带宽
        regularization: 正则化参数 λ

    Returns:
        预测值
    """
    ...
```

**与现有代码集成**:
- 不修改现有 `check_conditional_independence`（向后兼容）
- `PCAlgorithm.indep_test` 参数可传入 `kernel_ci_test` 以支持非线性 PC
- 在 `independence_test.py` 模块中添加 `kernel_independence_test()` 统一入口，根据数据特征自动选择线性/核检验

**测试策略**:
| 测试 | Benchmark 数据 | 验证内容 |
|------|---------------|---------|
| 线性关系 | X ~ N(0,1), Y = 2X + ε | HSIC 应拒绝独立 (p < 0.05) |
| 非线性 XOR | X ~ U(-1,1), Y = X² + ε | Fisher Z 不拒绝，HSIC 拒绝 |
| 非线性 sin | X ~ U(-3,3), Y = sin(X) + ε | Fisher Z 不拒绝（或弱），HSIC 拒绝 |
| 条件独立性 | Z ~ N(0,1), X=Z+ε₁, Y=Z+ε₂ | KCI(X,Y|Z) 应接受独立 |
| 独立变量 | X, Y ~ iid N(0,1) | HSIC 应接受独立 |

**预估代码量**: ~350 行（含测试 ~180 行）

---

### 2.4 前门准则效应估计

**问题**: 当前 `backdoor.py` 中 `satisfies_frontdoor_criterion` 仅做布尔判断，无估计实现。

**解决方案**: 实现前门调整公式的效应估计器。

**文件**: 扩展现有 `src/pycie/causal_discovery/parameter_estimator.py` 和 `backdoor.py`

**核心接口**:

```python
# backdoor.py 扩展

def identify_frontdoor_mediators(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
) -> Optional[Set[str]]:
    """自动识别满足前门准则的中介变量集

    前门准则条件:
    1. M 阻断所有 T→Y 的直接路径
    2. T→M 无未阻断后门路径
    3. M→Y 的所有后门路径被 T 阻断

    Args:
        graph: 因果图
        treatment: 干预变量
        outcome: 结果变量

    Returns:
        满足前门准则的中介集，或 None
    """
    ...

# parameter_estimator.py 扩展

class ParameterEstimator:
    # 新增方法

    def estimate_frontdoor_effect(
        self,
        treatment: str,
        outcome: str,
        data: pd.DataFrame,
        mediators: Optional[Set[str]] = None,
    ) -> CausalEffect:
        """前门准则效应估计

        前门公式:
        P(Y|do(T)) = Σ_m P(M=m|T) Σ_t' P(Y|M=m, T=t') P(T=t')

        线性高斯下简化为:
        ATE = β_{T→M} * β_{M→Y}

        其中:
        - β_{T→M}: T 对 M 的回归系数
        - β_{M→Y}: M 对 Y 的回归系数（控制 T）

        Args:
            treatment: 干预变量
            outcome: 结果变量
            data: 观测数据
            mediators: 中介变量集，None 时自动识别

        Returns:
            CausalEffect
        """
        ...
```

**与现有代码集成**:
- `ParameterEstimator.estimate_effect()` 增加 `identification_strategy="frontdoor"` 参数
- `AdjustmentSet` 类型已有 `satisfies_frontdoor` 字段，直接使用
- `CausalEffect.identification_method` 返回 "frontdoor"

**测试策略**:
| 测试 | Benchmark 数据 | 验证内容 |
|------|---------------|---------|
| 标准前门 | T→M→Y, U→T, U→Y (n=2000) | ATE 估计接近真实值 β_TM * β_MY |
| 与后门比较 | 无混杂 (n=500) | 前门和后门估计一致 |
| 多中介 | T→M1→M2→Y (n=2000) | 多中介链效应正确 |

**预估代码量**: ~180 行（含测试 ~120 行）

---

### 2.5 refute 模块（稳健性验证）

**问题**: 当前无任何因果推断结果的验证/反驳机制。

**解决方案**: 实现 DoWhy 风格的 refute 测试。

**文件**: `src/pycie/validation/refute.py`

**核心接口**:

```python
@dataclass
class RefutationResult:
    """单次反驳测试的结果"""
    method: str                     # 反驳方法
    original_estimate: float        # 原始效应估计
    refuted_estimate: float         # 反驳后效应估计
    difference: float               # 差异
    p_value: float                  # 显著性
    passed: bool                    # 是否通过（差异不显著）
    details: Dict[str, Any] = field(default_factory=dict)

@dataclass
class RefutationReport:
    """完整反驳报告"""
    results: List[RefutationResult]
    all_passed: bool
    summary: str

    def render(self) -> str:
        """生成可读报告"""
        ...

class Refuter:
    """因果效应估计的稳健性检验器

    支持的反驳方法:
    1. Placebo Treatment: 用随机变量替代处理变量
    2. Random Common Cause: 添加随机混杂变量
    3. Data Subset: 用数据子集重新估计
    4. Add Unobserved Confounder: 模拟隐变量
    5. Bootstrap: Bootstrap 重抽样
    """

    def __init__(
        self,
        graph: CausalGraph,
        treatment: str,
        outcome: str,
        data: pd.DataFrame,
        estimator: Optional[ParameterEstimator] = None,
    ): ...

    def refute_placebo(
        self,
        n_simulations: int = 100,
        seed: Optional[int] = None,
    ) -> RefutationResult:
        """安慰剂处理检验

        用随机变量替代 treatment 变量，效应估计应接近 0。

        如果原始效应显著而安慰剂效应不显著，说明因果识别合理。
        """
        ...

    def refute_random_common_cause(
        self,
        n_simulations: int = 100,
        seed: Optional[int] = None,
    ) -> RefutationResult:
        """随机共同原因检验

        添加一个与 treatment 和 outcome 都相关的随机变量，
        效应估计应基本不变。

        鲁棒的因果估计对未观测到的额外混杂应不敏感。
        """
        ...

    def refute_subset(
        self,
        fraction: float = 0.8,
        n_simulations: int = 100,
        seed: Optional[int] = None,
    ) -> RefutationResult:
        """数据子集检验

        用数据的随机子集重新估计效应，
        效应估计应基本不变（稳定性检验）。
        """
        ...

    def refute_bootstrap(
        self,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
    ) -> RefutationResult:
        """Bootstrap 检验

        通过重抽样估计效应的置信区间。
        """
        ...

    def run_all(
        self,
        methods: Optional[List[str]] = None,
    ) -> RefutationReport:
        """运行所有反驳测试，生成综合报告"""
        ...

# 便捷函数

def refute(
    graph: CausalGraph,
    treatment: str,
    outcome: str,
    data: pd.DataFrame,
    methods: List[str] = ["placebo", "random_common_cause", "subset"],
    n_simulations: int = 100,
) -> RefutationReport:
    """便捷反驳函数"""
    ...
```

**与现有代码集成**:
- 复用 `ParameterEstimator.estimate_effect()` 作为基础估计器
- 复用 `BackdoorCriterion` 识别调整集
- 新模块 `validation/__init__.py` 导出所有 refute 接口
- 顶层 `pycie/__init__.py` 添加 `refute` 导出

**测试策略**:
| 测试 | Benchmark 数据 | 验证内容 |
|------|---------------|---------|
| Placebo | T→Y (n=1000), 真实效应=0.5 | Placebo 效应 ≈ 0 (p > 0.05) |
| Random CC | T→Y (n=1000) | 添加随机 CC 后效应变化 < 10% |
| Subset | T→Y (n=2000) | 80% 子集效应与全数据效应差异 < 15% |
| 整合 | 完整 pipeline 数据 | 所有 refute 通过 |

**预估代码量**: ~320 行（含测试 ~200 行）

---

### 2.6 Meek 规则补全（4 条）

**问题**: v0.1 中 `_propagate_orientations` 仅实现了 Meek 规则 1 和 2 的不完整版本，缺少规则 3 和 4。

**解决方案**: 提取为独立模块，完整实现 4 条规则，供 PC 和 FCI 共用。

**文件**: `src/pycie/causal_discovery/meek_rules.py`

**核心接口**:

```python
class MeekRules:
    """Meek 规则完整实现 (Meek, 1995)

    输入: 骨架 + 部分定向（如 v-结构后的图）
    输出: 最大定向的 CPDAG（MEC 中的代表 DAG）

    规则 (对每条无向边 X - Y):

    R1: X → Y - Z 且 X, Z 不相邻  =>  定向 Y → Z
        (避免创建新的 v-结构)

    R2: X → Y → Z 且 X - Z 相邻  =>  定向 X → Z
        (避免创建有向环)

    R3: X → Z ← Y (v-结构) 且 X - W, Y - W, W - Z 且 W-Z 无向
        =>  定向 W → Z
        (v-结构诱导的定向传播)
        等价形式: X - Y, X → Z, Y → Z, Z - W 且 X,W 不相邻, Y,W 不相邻
        => 定向 Z → W

    R4: X → Z → Y 且 X - W, Y - W, W - Z (无向)
        且 X,W 不相邻, Y,W 不相邻
        =>  定向 Z → W
        (诱导定向规则)

    所有规则重复应用直到收敛。
    """

    def apply_all(self, graph: CausalGraph) -> CausalGraph:
        """迭代应用所有 4 条 Meek 规则直到收敛

        Args:
            graph: 骨架 + v-结构定向后的图

        Returns:
            最大定向的 CPDAG
        """
        changed = True
        while changed:
            changed = False
            changed |= self.apply_rule_1(graph)
            changed |= self.apply_rule_2(graph)
            changed |= self.apply_rule_3(graph)
            changed |= self.apply_rule_4(graph)
        return graph

    def apply_rule_1(self, graph: CausalGraph) -> bool: ...
    def apply_rule_2(self, graph: CausalGraph) -> bool: ...
    def apply_rule_3(self, graph: CausalGraph) -> bool: ...
    def apply_rule_4(self, graph: CausalGraph) -> bool: ...

    @staticmethod
    def would_create_cycle(graph: CausalGraph, source: str, target: str) -> bool:
        """检查定向 source→target 是否会创建有向环"""
        ...

    @staticmethod
    def would_create_v_structure(
        graph: CausalGraph, source: str, target: str
    ) -> bool:
        """检查定向 source→target 是否会创建新 v-结构"""
        ...
```

**与现有代码集成**:
- 替换 `PCAlgorithm._propagate_orientations` 为调用 `MeekRules.apply_all()`
- FCI 的 R1-R4 规则可复用 Meek 规则 1-2 的定向逻辑（R3-R4 需额外处理 PAG 标记）
- `causal_discovery/__init__.py` 添加 `MeekRules` 导出

**测试策略**:
| 测试 | Benchmark 图 | 验证内容 |
|------|-------------|---------|
| R1 基本 | X→Y-Z, X-Z 不相邻 | Y→Z 被正确定向 |
| R2 基本 | X→Y→Z, X-Z 无向 | X→Z 被正确定向 |
| R3 基本 | X→Z←Y, X-W, Y-W, W-Z (均无向) | W→Z 被正确定向 |
| R4 基本 | X→Z→Y, X-W, Y-W, W-Z (均无向) | Z→W 被正确定向 |
| 组合 | 4 变量复杂图 | 与已知 CPDAG 比对 |
| 无环性 | 任意图 | 应用后仍为 DAG |

**预估代码量**: ~250 行（含测试 ~150 行）

---

### 2.7 SCM 反事实正确实现

**问题**: v0.1 `causal_reasoning/__init__.py` 中 `CausalModel.counterfactual()` 的 Abduction 步骤有缺陷 -- `_abduce` 和 `_predict_with_exogenous` 使用简化的观测字典而非结构化数据，且 `_topological_order_excluding(None)` 在参数为 None 时行为未定义。

**解决方案**: 新建独立 SCM 子模块，基于线性结构方程模型实现正确的三步算法。

**文件**:
- `src/pycie/scm/structural_model.py`
- `src/pycie/scm/mechanisms.py`
- `src/pycie/scm/counterfactual.py`

**核心接口**:

```python
# scm/mechanisms.py

class StructuralMechanism(Protocol):
    """结构方程接口

    V = f(Pa(V)) + U
    """

    def __call__(self, parent_values: Dict[str, float], noise: float) -> float: ...

def linear_mechanism(
    coefficients: Dict[str, float],
    noise_std: float = 1.0,
) -> Callable[[Dict[str, float], float], float]:
    """线性结构方程: V = Σ β_i * Pa_i + U

    Args:
        coefficients: 父变量到系数的映射
        noise_std: 噪声标准差
    """
    def f(parent_values, noise):
        return sum(coeff * parent_values.get(var, 0)
                   for var, coeff in coefficients.items()) + noise
    return f

# scm/structural_model.py

@dataclass
class SCMNode:
    """SCM 中的变量节点"""
    name: str
    mechanism: Optional[Callable] = None  # 结构方程 f
    noise_std: float = 1.0               # 噪声标准差
    observed: bool = True                # 是否可观测

@dataclass
class StructuralCausalModel:
    """结构因果模型 (Pearl 2009)

    定义: M = <U, V, F>
    - U: 外生变量（噪声）
    - V: 内生变量
    - F: 结构方程集合

    支持三层因果推断:
    1. Association: P(Y|X) -- 条件分布
    2. Intervention: P(Y|do(X)) -- 干预分布
    3. Counterfactual: P(Y_x | X', Y') -- 反事实分布
    """

    def __init__(self):
        self.nodes: Dict[str, SCMNode] = {}
        self.graph: CausalGraph = CausalGraph(nodes=[], edges=[])
        self.fitted: Dict[str, Dict[str, float]] = {}  # 拟合的系数

    def add_variable(self, name: str, mechanism: Optional[Callable] = None,
                     noise_std: float = 1.0, observed: bool = True): ...

    def add_causal_edge(self, source: str, target: str, coefficient: float):
        """添加因果边，同时设置结构方程系数"""
        ...

    def fit(self, data: pd.DataFrame) -> 'StructuralCausalModel':
        """从数据拟合结构方程系数

        对每个内生变量 V，用其父变量做线性回归:
        V = Σ β_i * Pa_i + ε

        Args:
            data: 观测数据

        Returns:
            self
        """
        ...

    # --- 第一层: Association ---

    def query_association(self, query: str, given: Dict[str, float]) -> float:
        """P(Y | X=x) -- 条件期望"""
        ...

    # --- 第二层: Intervention ---

    def intervene(self, interventions: Dict[str, float]) -> Dict[str, float]:
        """P(Y | do(X=x)) -- 干预分布

        算法:
        1. 删除指向干预变量的所有入边（mutilated graph）
        2. 设置干预变量为固定值
        3. 按拓扑顺序计算下游变量
        """
        ...

    def do(self, **interventions) -> 'MutilatedModel':
        """便捷的 do-notation 接口

        model.do(X=5) 返回 mutilated model
        """
        ...

# scm/counterfactual.py

@dataclass
class CounterfactualQuery:
    """反事实查询"""
    given: Dict[str, float]       # 观测事实 (X'=x', Y'=y')
    antecedent: Dict[str, float]  # 假设干预 do(X=x)
    consequent: List[str]         # 感兴趣的变量

@dataclass
class CounterfactualResult:
    """反事实推理结果"""
    query: CounterfactualQuery
    estimates: Dict[str, float]   # 反事实值估计
    method: str                   # 计算方法

class CounterfactualEngine:
    """反事实推理引擎

    三步算法 (Pearl, 2009, Ch. 7):

    1. Abduction (溯因):
       从观测事实 U = V_observed - f(Pa(V))
       推断每个内生变量的噪声项 U_v

    2. Action (干预):
       修改结构方程: 对干预变量 X，替换 f_X 为常量 x

    3. Prediction (预测):
       使用步骤 1 的 U 值和修改后的方程
       按拓扑顺序计算所有变量

    正确实现要点:
    - Abduction 需要正确的回归残差计算
    - 干预必须切断入边而非仅设值
    - 预测必须使用相同的噪声项
    """

    def __init__(self, scm: StructuralCausalModel):
        self.scm = scm

    def abduce(self, observations: Dict[str, float]) -> Dict[str, float]:
        """步骤 1: 从观测事实推断噪声项

        对每个内生变量 V:
        U_V = V_observed - f_V(Pa(V))

        Args:
            observations: 所有变量的观测值

        Returns:
            每个内生变量的噪声项 U_V
        """
        exogenous = {}
        topo_order = self.scm.topological_order()

        for v in topo_order:
            if v not in self.scm.fitted:
                continue
            parents = self.scm.get_parents(v)
            parent_values = {p: observations.get(p, 0.0) for p in parents}
            coeffs = self.scm.fitted[v]

            # 结构方程预测值
            predicted = sum(
                coeffs.get(p, 0.0) * parent_values.get(p, 0.0)
                for p in parents
            )
            intercept = coeffs.get("__intercept__", 0.0)
            predicted += intercept

            # 噪声 = 观测值 - 预测
            observed = observations.get(v, 0.0)
            exogenous[v] = observed - predicted

        return exogenous

    def action(self, interventions: Dict[str, float]) -> Dict[str, Callable]:
        """步骤 2: 修改结构方程以反映干预

        对被干预变量 X: f_X 替换为常量 x
        其他变量方程不变。
        """
        modified = {}
        for v in self.scm.nodes:
            if v in interventions:
                # 干预: 替换为常量函数
                modified[v] = lambda _, val=interventions[v]: val
            else:
                modified[v] = None  # 使用原方程
        return modified

    def predict(
        self,
        exogenous: Dict[str, float],
        interventions: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """步骤 3: 使用噪声项和（可能的）干预进行预测

        Args:
            exogenous: 步骤 1 得到的噪声项
            interventions: 步骤 2 的干预

        Returns:
            所有变量的反事实值
        """
        result = {}
        topo_order = self.scm.topological_order()

        for v in topo_order:
            if interventions and v in interventions:
                result[v] = interventions[v]
                continue

            if v not in self.scm.fitted:
                continue

            parents = self.scm.get_parents(v)
            parent_values = {p: result.get(p, 0.0) for p in parents}
            coeffs = self.scm.fitted[v]

            predicted = sum(
                coeffs.get(p, 0.0) * parent_values.get(p, 0.0)
                for p in parents
            )
            intercept = coeffs.get("__intercept__", 0.0)

            # 预测 + 噪声
            noise = exogenous.get(v, 0.0)
            result[v] = predicted + intercept + noise

        return result

    def compute_counterfactual(
        self,
        query: CounterfactualQuery,
    ) -> CounterfactualResult:
        """完整反事实推理

        回答: "给定观测事实 given，如果做了 antecedent 干预，
        consequent 变量会取什么值？"

        Example:
            事实: 受教育年限=12, 收入=50000
            干预: 受教育年限=16 (do(Education=16))
            查询: 收入会是多少?
        """
        # Step 1: Abduction
        exogenous = self.abduce(query.given)

        # Step 2 + 3: Action + Prediction
        estimates = self.predict(exogenous, query.antecedent)

        return CounterfactualResult(
            query=query,
            estimates={v: estimates.get(v, 0.0) for v in query.consequent},
            method="abduction-action-prediction",
        )

    def individual_treatment_effect(
        self,
        observations: Dict[str, float],
        treatment: str,
        treated_value: float,
        outcomes: List[str],
    ) -> Dict[str, float]:
        """个体处理效应 (ITE)

        ITE = Y_do(T=treated) - Y_observed

        Args:
            observations: 个体观测值
            treatment: 处理变量
            treated_value: 干预值
            outcomes: 结果变量

        Returns:
            每个结果变量的 ITE
        """
        factual = observations.copy()
        counterfactual_query = CounterfactualQuery(
            given=observations,
            antecedent={treatment: treated_value},
            consequent=outcomes,
        )
        cf_result = self.compute_counterfactual(counterfactual_query)

        return {
            v: cf_result.estimates[v] - factual.get(v, 0.0)
            for v in outcomes
        }
```

**与现有代码集成**:
- 新模块 `scm/` 独立于 `causal_reasoning/`，但可互相引用
- `pycie/__init__.py` 新增 `StructuralCausalModel`, `CounterfactualEngine` 导出
- 现有的 `CausalModel.counterfactual()` 标记为 deprecated，引导用户使用新 SCM 模块

**测试策略**:
| 测试 | Benchmark 数据 | 验证内容 |
|------|---------------|---------|
| Abduction 正确性 | 已知 SCM (线性, n=1000) | 推断的噪声 ≈ 真实噪声 (MSE < 0.01) |
| 干预 vs do-calculus | T→M→Y (n=2000) | do(T) 结果 = backdoor 估计 |
| 反事实一致性 | X→Y 已知 SCM | ITE 与理论值误差 < 5% |
| 中介反事实 | T→M→Y | 自然间接效应 = f_T→M * f_M→Y |
| 端到端 | 3 变量链 (n=1000) | fit → counterfactual 全流程正确 |

**预估代码量**: ~480 行（含测试 ~250 行）

---

## 3. 集成概览

### 3.1 模块依赖图

```
independence_test.py ──┬── stable_pc.py ──┐
                       ├── fci/           │
                       └── meek_rules.py  │
                                          ├── types.py
                                          ├── __init__.py ──┬── refute.py
parameter_estimator.py ─┤                                   ├── scm/
backdoor.py ────────────┘                                   └── validation/
```

### 3.2 顶层 API 变更

```python
# pycie/__init__.py (v0.2 新增导出)

__all__ = [
    # v0.1 已有 (不变)
    "CausalGraph", "CausalEdge", "EdgeDirection",
    "DiscoveryResult", "CausalEffect",
    "PCAlgorithm", "pc_algorithm",
    "BackdoorCriterion", "is_d_separated", "identify_adjustment_set",
    "ParameterEstimator", "estimate_causal_effect", "bootstrap_confidence_interval",
    "CausalModel", "CausalReasoner",
    "CausalRelation", "CausalRelationType",
    "Intervention", "Counterfactual",
    "get_causal_reasoner",

    # v0.2 新增
    # stable-PC
    "StablePCAlgorithm", "stable_pc_algorithm",
    # FCI
    "FCIALgorithm", "PartialAncestralGraph",
    # Kernel CI
    "hsic_test", "kernel_ci_test",
    # 前门
    "identify_frontdoor_mediators",
    # Meek 规则
    "MeekRules",
    # Refute
    "Refuter", "refute", "RefutationReport",
    # SCM 反事实
    "StructuralCausalModel", "CounterfactualEngine",
    "CounterfactualQuery", "CounterfactualResult",
    "linear_mechanism",
]
```

---

## 4. 代码量预估

| 模块 | 源文件数 | 源码行数 | 测试行数 | 总计 |
|------|---------|---------|---------|------|
| stable-PC | 1 | 280 | 150 | 430 |
| FCI | 3 | 550 | 200 | 750 |
| Kernel CI / HSIC | 1 (扩展现有) | 350 | 180 | 530 |
| 前门准则 | 2 (扩展现有) | 180 | 120 | 300 |
| Refute 模块 | 1 | 320 | 200 | 520 |
| Meek 规则 | 1 | 250 | 150 | 400 |
| SCM 反事实 | 3 | 480 | 250 | 730 |
| 集成/类型/导出 | 2 | 120 | 80 | 200 |
| **合计** | **14** | **~2,530** | **~1,330** | **~3,860** |

---

## 5. 推荐实现顺序

```
Phase 1 (基础):  Meek 规则 → stable-PC → Kernel CI/HSIC
Phase 2 (扩展):  FCI 算法 → 前门准则
Phase 3 (验证):  Refute 模块 → SCM 反事实
```

理由:
1. Meek 规则最小改动，且是 stable-PC 和 FCI 的共同依赖
2. stable-PC 复用现有 PC 基础设施，风险低
3. Kernel CI 是独立模块，可并行开发
4. FCI 依赖 Meek 规则扩展和可能的 Kernel CI
5. 前门准则需要 parameter_estimator 扩展
6. Refute 和 SCM 是最高层模块，依赖底层全部就绪

---

## 6. 风险控制

| 风险 | 缓解措施 |
|------|---------|
| FCI 算法复杂度高 | 设置 max_depth 默认值 2，提供 fast 策略 |
| Kernel CI 对大数据集慢 | 提供 subsample 参数，默认 n_samples ≤ 500 |
| SCM 反事实依赖正确拟合 | fit 方法有收敛检查，回归失败时 raise 明确错误 |
| Meek 规则 R3/R4 实现困难 | 先用图论库 (networkx) 做原型，再纯 numpy 实现 |
