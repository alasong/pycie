"""PyCIE - Python Causal Inference Engine

A standalone causal inference engine implementing Judea Pearl's causal inference framework,
from automated causal discovery to do-calculus, counterfactual reasoning, and
heterogeneous treatment effect estimation.
"""

from .causal_discovery import (
    CausalGraph, CausalEdge, EdgeDirection, EdgeMark,
    DiscoveryResult, CausalEffect, AdjustmentSet, IndependenceTestResult,
    PCAlgorithm, pc_algorithm,
    StablePCAlgorithm, stable_pc_algorithm,
    FCIAlgorithm, fci_algorithm, PAGEdge, FCIResult,
    BackdoorCriterion, is_d_separated, identify_adjustment_set,
    ParameterEstimator, estimate_causal_effect, bootstrap_confidence_interval,
    IVEstimator, identify_instruments, estimate_iv,
    Refuter,
    check_conditional_independence, partial_correlation, fisher_z_test,
    generate_linear_data,
    estimate_propensity_score, estimate_ate_weighted, estimate_ate_matched,
    propensity_score_weighting, propensity_score_matching,
    compute_shd, compute_skeleton_precision_recall, compute_edge_f1,
    to_adjacency_matrix, from_adjacency_matrix, is_dag, markov_blanket,
    save_graph, load_graph, graph_to_dict, dict_to_graph,
    SensitivityAnalyzer, SensitivityResult, RobustnessResult, PlaceboResult,
    sensitivity_to_unobserved_confounder, robustness_value, placebo_test,
    estimate_mediation, decompose_total_effect, mediation_analysis,
    DoubleMLEstimator, estimate_dml,
    SLearner, TLearner, XLearner, estimate_cate,
    estimate_multi_effect, estimate_dose_response, multi_effect, dose_response,
)
from .causal_reasoning import (
    CausalModel, CausalReasoner, CausalRelation,
    CausalRelationType, Intervention, Counterfactual,
    get_causal_reasoner, causal_graph_to_model, model_to_causal_graph,
)

__version__ = "0.1.0"

__all__ = [
    # Core types
    "CausalGraph", "CausalEdge", "EdgeDirection", "EdgeMark",
    "DiscoveryResult", "CausalEffect", "AdjustmentSet", "IndependenceTestResult",
    # PC Algorithm
    "PCAlgorithm", "pc_algorithm",
    # Stable-PC
    "StablePCAlgorithm", "stable_pc_algorithm",
    # FCI
    "FCIAlgorithm", "fci_algorithm", "PAGEdge", "FCIResult",
    # Backdoor / Frontdoor
    "BackdoorCriterion", "is_d_separated", "identify_adjustment_set",
    # Parameter Estimation
    "ParameterEstimator", "estimate_causal_effect", "bootstrap_confidence_interval",
    # Independence Testing
    "check_conditional_independence", "partial_correlation", "fisher_z_test",
    # IV Estimation
    "IVEstimator", "identify_instruments", "estimate_iv",
    # Refutation
    "Refuter",
    # Data Generation
    "generate_linear_data",
    # Propensity Score
    "estimate_propensity_score", "estimate_ate_weighted", "estimate_ate_matched",
    "propensity_score_weighting", "propensity_score_matching",
    # Double ML
    "DoubleMLEstimator", "estimate_dml",
    # Meta-Learners
    "SLearner", "TLearner", "XLearner", "estimate_cate",
    # Multi-Effect
    "estimate_multi_effect", "estimate_dose_response", "multi_effect", "dose_response",
    # Sensitivity
    "SensitivityAnalyzer", "SensitivityResult", "RobustnessResult", "PlaceboResult",
    "sensitivity_to_unobserved_confounder", "robustness_value", "placebo_test",
    # Mediation
    "estimate_mediation", "decompose_total_effect", "mediation_analysis",
    # Graph Utilities
    "compute_shd", "compute_skeleton_precision_recall", "compute_edge_f1",
    "to_adjacency_matrix", "from_adjacency_matrix", "is_dag", "markov_blanket",
    # Serialization
    "save_graph", "load_graph", "graph_to_dict", "dict_to_graph",
    # Causal Reasoning (SCM)
    "CausalModel", "CausalReasoner", "CausalRelation",
    "CausalRelationType", "Intervention", "Counterfactual",
    "get_causal_reasoner", "causal_graph_to_model", "model_to_causal_graph",
]
