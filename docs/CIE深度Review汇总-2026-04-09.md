# CIE 因果推理引擎 — 深度 Review 汇总报告

> 生成时间：2026-04-09 | Review 轮次：6 轮 | 状态：v0.1.0 ready

---

## 一、项目拆分完成情况

### 已从 ~/sks 拆分出的文件

| 模块 | 文件数 | 说明 |
|------|--------|------|
| `src/pycie/causal_discovery/` | 6 | 因果发现核心模块 |
| `src/pycie/causal_reasoning/` | 1 | SCM + do-calculus + 反事实推理 |
| `src/pycie/__init__.py` | 1 | 包入口，统一导出 API |
| `tests/test_causal_discovery.py` | 1 | 12 个单元测试（全绿） |
| `examples/` | 2 | 演示脚本 |
| `docs/` | 2 | 分析文档 + 设计文档 |

### 发布基础设施

| 文件 | 状态 |
|------|------|
| `pyproject.toml` | 已完成，含 dev/docs 依赖组、ruff/mypy 配置 |
| `README.md` | 已完成，含 badges、安装、快速入门、对比表、引用 |
| `LICENSE` | MIT 许可证 |
| `.gitignore` | 完整 |
| `CHANGELOG.md` | Keep a Changelog 格式 |
| `CONTRIBUTING.md` | 贡献指南 |
| `CODE_OF_CONDUCT.md` | Contributor Covenant |
| `SECURITY.md` | 安全策略 |
| `ROADMAP.md` | v0.2-v0.4 路线图 |
| `.github/workflows/ci.yml` | CI 矩阵测试 |
| `.github/workflows/release.yml` | PyPI 自动发布 |
| `docs/source/` | Sphinx 文档框架 |

---

## 二、代码审查发现（6 轮 Review）

### CRITICAL（已修复）

| # | 问题 | 状态 |
|---|------|------|
| C1 | 包路径不一致：`src/` 目录导致 `import pycie` 失败 | ✅ 已修复：重命名为 `src/pycie/` |
| C2 | `pc_algorithm.py:405` 使用 bare `except:` | ✅ 已修复：改为 `except (np.linalg.LinAlgError, ValueError)` |
| C3 | `parameter_estimator.py:258` bootstrap 循环中 bare `except:` 静默丢弃错误 | ✅ 已修复：具体异常类型捕获 |

### HIGH（已修复 / 待修复）

| # | 问题 | 状态 |
|---|------|------|
| H1 | `CausalEffect.is_significant()` 使用 `alpha * SE` 而非 `z_value * SE` | ✅ 已修复：使用 `stats.norm.ppf(1-alpha/2) * SE` |
| H2 | `_is_collider` 在 CPDAG 中不处理无向边 | ✅ 已修复：保守处理无向边 |
| H3 | `satisfies_frontdoor_criterion` 使用无向路径搜索而非有向路径 | ⏳ 待修复（不影响当前功能） |
| H4 | `mutual_information_test` 自由度指数增长 | ⏳ 待修复（需重新设计检验方法） |

### MEDIUM（待改进）

| # | 问题 |
|---|------|
| M1 | `CausalGraph.get_edge` 在反向查找时丢失元数据 |
| M2 | Meek 规则实现不完整（缺少规则 3/4） |
| M3 | `batch_independence_tests` 忽略 `max_cond_size` 参数 |
| M4 | `_find_all_paths` max_depth=10 硬编码 |
| M5 | `AdjustmentSet.minimal` 对空集逻辑反转 |
| M6 | `_regression_residual` 失败时返回原数据可能污染结果 |

### 架构级发现

| # | 发现 | 优先级 |
|---|------|--------|
| A1 | `causal_discovery` 和 `causal_reasoning` 使用两套独立图表示，无法互通 | P0 |
| A2 | SCM 反事实推理的 Abduction 步骤是占位实现 | P0 |
| A3 | 缺少 refute（反驳验证）模块，无法评估估计稳健性 | P0 |
| A4 | 仅支持线性高斯假设，非线性因果完全无法发现 | P1 |
| A5 | 无隐变量处理（缺少 FCI 算法） | P1 |
| A6 | 无倾向得分匹配 / IPTW / Double ML 等现代估计方法 | P1 |

---

## 三、GitHub 开源项目对比

| 项目 | Stars | 优势 | CIE 的差异化空间 |
|------|-------|------|-----------------|
| DoWhy | 8,049 | 四步工作流、refute、do-calculus | CIE 集成 LLM + 因果发现一体化 |
| CausalML | 5,800 | Uplift modeling、meta-learners | CIE 做因果发现 + 推断完整链路 |
| causal-learn | 1,575 | 因果发现算法最全 | CIE 做 LLM 集成 + 端到端流程 |
| CausalNex | 2,453 | 商业场景、NOTEARS | CIE 更新更活跃、开源更友好 |

**关键空白**：无项目同时具备（因果发现 + do-calculus + LLM 集成 + 端到端流程）。

---

## 四、战略定位结论

### LLM 时代 CIE 定位：**LLM 的因果推理基础设施层**

- **类比**：NumPy 之于 Python 数据科学
- **护城河**：Pearl 框架的形式化正确性（LLM 最难复制的能力）
- **架构**：三层混合（LLM 理解 → CIE 验证/推理 → LLM 解释）
- **风险**：LLM 架构突破概率 20-30%（3-5 年），应对策略是开放 API 成为生态基础设施

### 方向评估：8.5/10 — 值得投入

| 维度 | 评分 | 理由 |
|------|------|------|
| 技术价值 | 9.5/10 | LLM 因果缺陷是根本性的，非规模可扩展 |
| 商业前景 | 8.5/10 | 营销/推荐是最佳切入点 |
| 竞争格局 | 8.0/10 | 有玩家但不拥挤，空白清晰 |
| 技术成熟度 | 4.0/10 | v0.1.0 仅覆盖基础能力，大量关键算法缺失 |
| 综合 | 8.5/10 | 方向正确，需要持续投入 6-18 个月 |

---

## 五、版本路线图（更新版）

### v0.2.x — 可靠性修复 + 核心补全
- [x] 包结构修复
- [x] 异常处理修复
- [x] 显著性检验修复
- [ ] stable-PC（消除顺序敏感性）
- [ ] FCI 算法（处理隐变量）
- [ ] 前门准则效应估计
- [ ] Kernel CI / HSIC（非线性独立性检验）
- [ ] SCM 反事实推理正确实现
- [ ] refute 模块（placebo / random common cause）

### v0.3.x — LLM 集成 + 现代估计方法
- [ ] LLM 辅助因果发现（领域知识注入）
- [ ] 自然语言因果查询接口
- [ ] GES / LiNGAM 算法
- [ ] 倾向得分匹配 + IPTW
- [ ] Double ML + Causal Forest
- [ ] LangChain / LlamaIndex 集成

### v0.4.x — 生产就绪
- [ ] Benchmark 测试套件
- [ ] PCMCI 时序因果发现
- [ ] 敏感性分析（E-value）
- [ ] API 服务化（FastAPI）
- [ ] 可视化输出（graphviz）
- [ ] 报告自动生成

---

## 六、当前文件清单

```
/home/song/CIE/
├── src/pycie/
│   ├── __init__.py                    # 包入口，统一 API
│   ├── causal_discovery/
│   │   ├── __init__.py
│   │   ├── types.py
│   │   ├── pc_algorithm.py
│   │   ├── independence_test.py
│   │   ├── backdoor.py
│   │   └── parameter_estimator.py
│   └── causal_reasoning/
│       └── __init__.py                # CausalModel, CausalReasoner, SCM
├── tests/
│   └── test_causal_discovery.py       # 12 tests, all passing
├── examples/
│   ├── demo_true_causal_reasoning.py
│   └── demo_reasoning_process.py
├── docs/
│   ├── 因果推理引擎分析报告-2026-04-09.md
│   ├── 真正的因果推理系统设计-100轮.md
│   └── CIE深度Review汇总-2026-04-09.md  # 本报告
├── .github/
│   ├── workflows/
│   │   ├── ci.yml
│   │   └── release.yml
│   └── ISSUE_TEMPLATE/
│       ├── bug_report.yml
│       ├── feature_request.yml
│       └── docs_improvement.yml
├── pyproject.toml
├── README.md
├── LICENSE
├── .gitignore
├── CHANGELOG.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
└── ROADMAP.md
```

---

*本报告基于 6 轮深度 Review，包括代码架构审查、API 对比分析、算法完备性分析、发布方案审查、LLM 战略定位分析。*
