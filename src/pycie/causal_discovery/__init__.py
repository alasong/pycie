"""Causal Discovery Module - Automated causal relationship discovery from data.

Implements core algorithms for automatically discovering causal structure from observational data.
"""

import warnings

from .types import (
    CausalGraph,
    CausalEdge,
    EdgeDirection,
    EdgeMark,
    DiscoveryResult,
    CausalEffect,
    AdjustmentSet,
    IndependenceTestResult,
)
from .pc_algorithm import PCAlgorithm, pc_algorithm
from .stable_pc import StablePCAlgorithm, stable_pc_algorithm
from .fci_algorithm import FCIAlgorithm, fci_algorithm, PAGEdge, FCIResult

# Conditional independence tests (optional import)
try:
    from .independence_test import (
        check_conditional_independence,
        partial_correlation,
        fisher_z_test,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: conditional independence test module unavailable (independence_test): {e}\n"
        f"Install required dependencies: pip install pycie[independence]",
        ImportWarning,
        stacklevel=2,
    )

# Backdoor criterion (optional import)
try:
    from .backdoor import (
        BackdoorCriterion,
        identify_adjustment_set,
        is_d_separated,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: backdoor criterion module unavailable (backdoor): {e}\n"
        f"Install required dependencies: pip install pycie[backdoor]",
        ImportWarning,
        stacklevel=2,
    )

# Parameter estimation (optional import)
try:
    from .parameter_estimator import (
        ParameterEstimator,
        estimate_causal_effect,
        bootstrap_confidence_interval,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: parameter estimation module unavailable (parameter_estimator): {e}\n"
        f"Install required dependencies: pip install pycie[estimation]",
        ImportWarning,
        stacklevel=2,
    )

# IV Estimation (optional import)
try:
    from .iv_estimator import (
        IVEstimator,
        identify_instruments,
        estimate_iv,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: IV estimation module unavailable (iv_estimator): {e}\n"
        f"Install required dependencies: pip install pycie[estimation]",
        ImportWarning,
        stacklevel=2,
    )

# Refutation (optional import)
try:
    from .refute import Refuter
except ImportError as e:
    warnings.warn(
        f"Causal discovery: refutation module unavailable (refute): {e}\n"
        f"Install required dependencies: pip install pycie[refutation]",
        ImportWarning,
        stacklevel=2,
    )

# Data generators (optional import)
try:
    from .data_generators import generate_linear_data
except ImportError as e:
    warnings.warn(
        f"Causal discovery: data generation module unavailable (data_generators): {e}\n"
        f"Install required dependencies: pip install pycie[generators]",
        ImportWarning,
        stacklevel=2,
    )

# Propensity Score (optional import)
try:
    from .propensity_score import (
        estimate_propensity_score,
        estimate_ate_weighted,
        estimate_ate_matched,
        propensity_score_weighting,
        propensity_score_matching,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: propensity score module unavailable (propensity_score): {e}\n"
        f"Install required dependencies: pip install pycie[estimation]",
        ImportWarning,
        stacklevel=2,
    )

# Graph utilities (optional import)
try:
    from .graph_utils import (
        compute_shd,
        compute_skeleton_precision_recall,
        compute_edge_f1,
        to_adjacency_matrix,
        from_adjacency_matrix,
        is_dag,
        markov_blanket,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: graph utilities module unavailable (graph_utils): {e}\n"
        f"Install required dependencies: pip install pycie[graph_utils]",
        ImportWarning,
        stacklevel=2,
    )

# Sensitivity Analysis (optional import)
try:
    from .sensitivity import (
        SensitivityAnalyzer,
        SensitivityResult,
        RobustnessResult,
        PlaceboResult,
        sensitivity_to_unobserved_confounder,
        robustness_value,
        placebo_test,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: sensitivity analysis module unavailable (sensitivity): {e}\n"
        f"Install required dependencies: pip install pycie[sensitivity]",
        ImportWarning,
        stacklevel=2,
    )

# Serialization (optional import)
try:
    from .serialization import (
        save_graph,
        load_graph,
        graph_to_dict,
        dict_to_graph,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: serialization module unavailable (serialization): {e}\n"
        f"Install required dependencies: pip install pycie[serialization]",
        ImportWarning,
        stacklevel=2,
    )

# Mediation Analysis (optional import)
try:
    from .mediation import (
        estimate_mediation,
        decompose_total_effect,
        mediation_analysis,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: mediation analysis module unavailable (mediation): {e}\n"
        f"Install required dependencies: pip install pycie[estimation]",
        ImportWarning,
        stacklevel=2,
    )

# DML Estimation (optional import)
try:
    from .dml_estimator import (
        DoubleMLEstimator,
        estimate_dml,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: DML estimation module unavailable (dml_estimator): {e}\n"
        f"Install required dependencies: pip install pycie[estimation]",
        ImportWarning,
        stacklevel=2,
    )

# Meta-Learners CATE Estimation (optional import)
try:
    from .meta_learners import (
        SLearner,
        TLearner,
        XLearner,
        estimate_cate,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: Meta-Learner module unavailable (meta_learners): {e}\n"
        f"Install required dependencies: pip install pycie[estimation]",
        ImportWarning,
        stacklevel=2,
    )

# Multi-Effect Estimation (optional import)
try:
    from .multi_effect import (
        estimate_multi_effect,
        estimate_dose_response,
        multi_effect,
        dose_response,
    )
except ImportError as e:
    warnings.warn(
        f"Causal discovery: multi-effect estimation module unavailable (multi_effect): {e}\n"
        f"Install required dependencies: pip install pycie[estimation]",
        ImportWarning,
        stacklevel=2,
    )

__all__ = [
    # Core types
    "CausalGraph",
    "CausalEdge",
    "EdgeDirection",
    "EdgeMark",
    "DiscoveryResult",
    "CausalEffect",
    "AdjustmentSet",
    "IndependenceTestResult",
    # PC Algorithm
    "PCAlgorithm",
    "pc_algorithm",
    # Stable-PC Algorithm
    "StablePCAlgorithm",
    "stable_pc_algorithm",
    # FCI Algorithm
    "FCIAlgorithm",
    "fci_algorithm",
    "PAGEdge",
    "FCIResult",
    # Parameter estimation
    "ParameterEstimator",
    "estimate_causal_effect",
    "bootstrap_confidence_interval",
    # IV estimation
    "IVEstimator",
    "identify_instruments",
    "estimate_iv",
    # Refutation
    "Refuter",
    # Data generation
    "generate_linear_data",
    # Propensity score
    "estimate_propensity_score",
    "estimate_ate_weighted",
    "estimate_ate_matched",
    "propensity_score_weighting",
    "propensity_score_matching",
    # Sensitivity analysis
    "SensitivityAnalyzer",
    "SensitivityResult",
    "RobustnessResult",
    "PlaceboResult",
    "sensitivity_to_unobserved_confounder",
    "robustness_value",
    "placebo_test",
    # Graph utilities
    "compute_shd",
    "compute_skeleton_precision_recall",
    "compute_edge_f1",
    "to_adjacency_matrix",
    "from_adjacency_matrix",
    "is_dag",
    "markov_blanket",
    # Serialization
    "save_graph",
    "load_graph",
    "graph_to_dict",
    "dict_to_graph",
    # DML estimation
    "DoubleMLEstimator",
    "estimate_dml",
    # Mediation analysis
    "estimate_mediation",
    "decompose_total_effect",
    "mediation_analysis",
    # Multi-effect estimation
    "estimate_multi_effect",
    "estimate_dose_response",
    "multi_effect",
    "dose_response",
    # Meta-learners CATE
    "SLearner",
    "TLearner",
    "XLearner",
    "estimate_cate",
]
