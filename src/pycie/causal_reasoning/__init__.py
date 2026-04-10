"""Causal Inference Layer - Core Innovation of Super Intelligence

Implementation based on Judea Pearl's causal inference framework:
1. Structural Causal Models (SCM)
2. Interventional Reasoning (do-calculus)
3. Counterfactual Reasoning
4. Causal Discovery

This is the key capability that distinguishes "intelligence" from "pattern matching"
"""

from collections import deque
from typing import Dict, List, Any, Optional, Callable, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import pandas as pd


class CausalRelationType(Enum):
    """Causal relation types"""
    DIRECT = "direct"        # Direct causation
    MEDIATED = "mediated"    # Mediated causation
    SPURIOUS = "spurious"    # Spurious correlation
    CONFOUNDED = "confounded"  # Confounded correlation


@dataclass
class CausalRelation:
    """Causal relation"""
    cause: str                           # Cause variable
    effect: str                          # Effect variable
    relation_type: CausalRelationType    # Causal type
    mechanism: Optional[Callable] = None # Causal mechanism function
    strength: float = 1.0                # Causal strength
    confidence: float = 0.8              # Confidence
    evidence: List[str] = field(default_factory=list)  # Evidence


@dataclass
class Intervention:
    """Intervention

    Represents the do(X = x) operation
    """
    variable: str        # Variable being intervened on
    value: Any          # Value to set
    context: Dict[str, Any] = field(default_factory=dict)  # Context


@dataclass
class Counterfactual:
    """Counterfactual reasoning

    Answers "what would have happened if..."
    """
    factual_world: Dict[str, Any]    # Factual world state
    intervention: Intervention  # Hypothetical intervention
    counterfactual_world: Optional[Dict[str, Any]] = None  # Counterfactual world state


class CausalModel:
    """Structural Causal Model (SCM)

    Core components:
    1. Causal graph: DAG representing causal relationships between variables
    2. Structural equations: generative mechanism for each variable
    3. Exogenous variables: external noise to the system
    """

    def __init__(self, name: str = "default"):
        self.name = name

        # Causal graph (adjacency list representation)
        self.causal_graph: Dict[str, List[str]] = {}  # cause -> [effects]
        self.reverse_graph: Dict[str, List[str]] = {}  # effect -> [causes]

        # Variable sets
        self.variables: Set[str] = set()
        self.exogenous: Set[str] = set()  # Exogenous variables
        self.endogenous: Set[str] = set()  # Endogenous variables

        # Structural equations: effect = f(causes, noise)
        self.structural_equations: Dict[str, Callable] = {}

        # Causal relations storage
        self.relations: Dict[Tuple[str, str], CausalRelation] = {}

        # Observations (for causal discovery)
        self.observations: List[Dict] = []

    def add_variable(self, name: str, is_exogenous: bool = False) -> None:
        """Add a variable"""
        self.variables.add(name)
        if is_exogenous:
            self.exogenous.add(name)
        else:
            self.endogenous.add(name)

        if name not in self.causal_graph:
            self.causal_graph[name] = []
        if name not in self.reverse_graph:
            self.reverse_graph[name] = []

    def add_causal_relation(self, relation: CausalRelation) -> None:
        """Add a causal relation

        This is the core operation: establishing causation rather than correlation
        """
        cause, effect = relation.cause, relation.effect

        # Ensure variables exist
        self.add_variable(cause)
        self.add_variable(effect)

        # Check if it would create a cycle (DAG does not allow cycles)
        if self._would_create_cycle(cause, effect):
            raise ValueError(f"Adding {cause} → {effect} would create a cycle; causal graph must be a DAG")

        # Add edge to causal graph
        if effect not in self.causal_graph[cause]:
            self.causal_graph[cause].append(effect)
        if cause not in self.reverse_graph[effect]:
            self.reverse_graph[effect].append(cause)

        # Store relation
        self.relations[(cause, effect)] = relation

        # If there is a mechanism function, add it to structural equations
        if relation.mechanism:
            self.structural_equations[effect] = relation.mechanism

    def _would_create_cycle(self, cause: str, effect: str) -> bool:
        """Check if adding an edge would create a cycle"""
        # If effect can reach cause, then adding cause→effect would create a cycle
        visited = set()
        queue: deque = deque([effect])

        while queue:
            current = queue.popleft()
            if current == cause:
                return True
            if current in visited:
                continue
            visited.add(current)

            for next_var in self.causal_graph.get(current, []):
                if next_var not in visited:
                    queue.append(next_var)

        return False

    def get_direct_causes(self, variable: str) -> List[str]:
        """Get direct causes of a variable"""
        return self.reverse_graph.get(variable, [])

    def get_direct_effects(self, variable: str) -> List[str]:
        """Get direct effects of a variable"""
        return self.causal_graph.get(variable, [])

    def get_ancestors(self, variable: str) -> Set[str]:
        """Get all ancestor nodes (all direct and indirect causes)"""
        ancestors = set()
        to_visit = list(self.get_direct_causes(variable))

        while to_visit:
            current = to_visit.pop()
            if current not in ancestors:
                ancestors.add(current)
                to_visit.extend(self.get_direct_causes(current))

        return ancestors

    def get_descendants(self, variable: str) -> Set[str]:
        """Get all descendant nodes (all direct and indirect effects)"""
        descendants = set()
        to_visit = list(self.get_direct_effects(variable))

        while to_visit:
            current = to_visit.pop()
            if current not in descendants:
                descendants.add(current)
                to_visit.extend(self.get_direct_effects(current))

        return descendants

    def find_path(self, source: str, target: str) -> Optional[List[str]]:
        """Find a causal path (returns first path found)"""
        if source == target:
            return [source]

        visited = set()
        queue: deque = deque([(source, [source])])

        while queue:
            current, path = queue.popleft()

            for next_var in self.causal_graph.get(current, []):
                if next_var == target:
                    return path + [next_var]
                if next_var not in visited:
                    visited.add(next_var)
                    queue.append((next_var, path + [next_var]))

        return None

    def find_all_paths(self, source: str, target: str,
                       max_depth: int = 10) -> List[List[str]]:
        """Find all causal paths

        Uses DFS to traverse all possible paths, for multi-path causal analysis.

        Args:
            source: Starting variable
            target: Target variable
            max_depth: Maximum search depth (to prevent infinite loops)

        Returns:
            List of all causal paths
        """
        if source == target:
            return [[source]]

        all_paths = []
        visited_in_path = set()  # Nodes in current path

        def dfs(current: str, path: List[str]):
            if len(path) > max_depth:
                return

            if current == target:
                all_paths.append(path.copy())
                return

            visited_in_path.add(current)

            for next_var in self.causal_graph.get(current, []):
                if next_var not in visited_in_path:
                    path.append(next_var)
                    dfs(next_var, path)
                    path.pop()

            visited_in_path.remove(current)

        dfs(source, [source])
        return all_paths

    def compute_total_effect(self, source: str, target: str,
                             low_value: float = 0.0,
                             high_value: float = 1.0) -> float:
        """Compute total causal effect via intervention simulation

        Uses do(X=high) - do(X=low) to compute total effect,
        which is more accurate than path aggregation since it accounts for path interactions.

        Args:
            source: Cause variable
            target: Effect variable
            low_value: Low intervention value
            high_value: High intervention value

        Returns:
            Total causal effect (can be negative)
        """
        try:
            low_result = self.intervene(Intervention(source, low_value))
            high_result = self.intervene(Intervention(source, high_value))
            return high_result.get(target, 0) - low_result.get(target, 0)
        except (ValueError, KeyError):
            # Fall back to path aggregation method
            return self._compute_effect_via_paths(source, target)

    def _compute_effect_via_paths(self, source: str, target: str) -> float:
        """Compute causal effect via path aggregation (fallback method)"""
        paths = self.find_all_paths(source, target)
        if not paths:
            return 0.0

        path_effects = []
        for path in paths:
            path_effect = 1.0
            for i in range(len(path) - 1):
                cause, effect = path[i], path[i + 1]
                relation = self.relations.get((cause, effect))
                if relation:
                    path_effect *= relation.strength
                else:
                    path_effect *= 0.5
            path_effect *= (0.9 ** (len(path) - 2))
            path_effects.append(path_effect)

        # Aggregate using algebraic sum (paths may cancel each other out)
        return sum(path_effects) / len(path_effects)

    def intervene(self, intervention: Intervention) -> Dict[str, Any]:
        """Interventional reasoning: do(X = x)

        Core idea:
        1. Cut all causal edges pointing to the intervened variable
        2. Force-set the variable value
        3. Recompute downstream variables

        This is the key capability that distinguishes causal reasoning from correlation
        """
        var = intervention.variable
        val = intervention.value

        if var not in self.variables:
            raise ValueError(f"Variable {var} does not exist in the model")

        # Create modified model
        result = {var: val}

        # Topological sort to determine computation order
        order = self._topological_order_excluding(var)

        # Compute other variables in order
        for v in order:
            if v == var:
                continue

            # Get direct causes
            causes = self.get_direct_causes(v)

            # If the intervened variable is among the causes, use the intervention value
            cause_values = {}
            for c in causes:
                if c == var:
                    cause_values[c] = val
                elif c in result:
                    cause_values[c] = result[c]
                elif c in intervention.context:
                    cause_values[c] = intervention.context[c]
                elif c in self.exogenous:
                    raise ValueError(
                        f"Exogenous variable '{c}' is a cause of '{v}' but not provided "
                        f"in the intervention context. Please add '{c}' to the context "
                        f"dict when creating the Intervention, e.g.: "
                        f"Intervention('{var}', {val}, context={{'{c}': <value>}})"
                    )
                else:
                    # Endogenous variable not yet computed — should not happen in a valid DAG
                    raise ValueError(
                        f"Cannot compute '{v}': its cause '{c}' has no available value. "
                        f"Ensure all upstream exogenous variables are provided in context."
                    )

            # Apply structural equations
            if v in self.structural_equations:
                result[v] = self.structural_equations[v](cause_values)
            else:
                # Cannot perform correct causal reasoning without structural equation
                raise ValueError(
                    f"Variable '{v}' has no structural equation defined. "
                    f"Define a causal mechanism function via add_causal_relation(mechanism=...)."
                )

        return result

    def counterfactual(self, counterfactual: Counterfactual) -> Dict:
        """Counterfactual reasoning

        Three-step algorithm:
        1. Abduction: Infer exogenous variables from factual observations
        2. Action: Apply the intervention
        3. Prediction: Predict using the same exogenous variables

        Answers: "What would have happened if a different choice was made?"
        """
        # Step 1: Abduction - Infer exogenous variables from observations
        exogenous_values = self._abduce(counterfactual.factual_world)

        # Step 2: Action - Apply intervention
        modified_world = counterfactual.factual_world.copy()
        modified_world[counterfactual.intervention.variable] = counterfactual.intervention.value

        # Step 3: Prediction - Predict using the same exogenous variables
        # Skip the intervened variable so it is not overwritten by structural equation
        counterfactual_world = self._predict_with_exogenous(
            modified_world,
            exogenous_values,
            skip_vars={counterfactual.intervention.variable}
        )

        counterfactual.counterfactual_world = counterfactual_world
        return counterfactual_world

    def generate_data(self, n: int = 100, noise_std: dict | None = None,
                      seed: int | None = None) -> pd.DataFrame:
        """Generate synthetic data from the structural equations.

        Samples exogenous variables from N(0, 1) by default, then uses
        topological ordering to generate endogenous variable values.

        Args:
            n: Number of samples to generate.
            noise_std: Optional dict mapping endogenous variable names to their
                       noise standard deviation.  Variables not present default
                       to std=1.0.
            seed: Random seed for reproducibility.

        Returns:
            pandas DataFrame with one column per variable.
        """
        rng = np.random.default_rng(seed)
        noise_std = noise_std or {}

        result: Dict[str, np.ndarray] = {}

        # Sample exogenous variables from N(0, 1)
        for var in self.exogenous:
            result[var] = rng.standard_normal(n)

        # Generate endogenous variables in topological order
        for var in self._topological_order_excluding(None):
            if var in self.exogenous:
                continue

            if var in self.structural_equations:
                causes = self.get_direct_causes(var)
                cause_values = {c: result[c] for c in causes}
                predicted = self.structural_equations[var](cause_values)
                # Ensure predicted is an array
                if np.isscalar(predicted):
                    predicted = np.full(n, predicted)
                std = noise_std.get(var, 1.0)
                noise = rng.standard_normal(n) * std
                result[var] = predicted + noise
            else:
                # No structural equation: just sample noise
                std = noise_std.get(var, 1.0)
                result[var] = rng.standard_normal(n) * std

        return pd.DataFrame(result)

    def sample_counterfactual(self, factual: Dict[str, Any], n_samples: int = 100,
                              seed: int | None = None) -> pd.DataFrame:
        """Sample counterfactual worlds given a factual observation.

        Uses the abduction-action-prediction pattern:
        1. Abduce the exogenous noise from the factual observation.
        2. Draw new exogenous noise for N(0, noise) counterfactual worlds.
        3. Predict counterfactual values using the abduced structural
           relationships but with freshly drawn noise.

        Args:
            factual: Dict of observed values for all relevant variables.
            n_samples: Number of counterfactual samples to draw.
            seed: Random seed for reproducibility.

        Returns:
            DataFrame of counterfactual samples (one row per sample).
        """
        rng = np.random.default_rng(seed)

        # Step 1: Abduce exogenous noise from factual observation
        factual_noise = self._abduce(factual)

        # Build result
        result: Dict[str, np.ndarray] = {}

        # Factual variables that are exogenous are kept as-is
        for var in self.exogenous:
            if var in factual:
                result[var] = np.full(n_samples, factual[var])

        # Generate counterfactual endogenous variables in topological order
        for var in self._topological_order_excluding(None):
            if var in self.exogenous:
                continue

            causes = self.get_direct_causes(var)
            cause_values = {c: result[c] for c in causes if c in result}
            # Fill missing causes with factual values
            for c in causes:
                if c not in cause_values:
                    cause_values[c] = factual.get(c, 0)

            if var in self.structural_equations:
                predicted = self.structural_equations[var](cause_values)
                if np.isscalar(predicted):
                    predicted = np.full(n_samples, predicted)
                # Add new noise drawn from the same distribution
                noise_std = abs(factual_noise.get(var, 0))
                if noise_std == 0:
                    noise_std = 1.0
                noise = rng.standard_normal(n_samples) * noise_std
                result[var] = predicted + noise
            else:
                result[var] = np.full(n_samples, factual.get(var, 0))

        return pd.DataFrame(result)

    def explain_why(self, effect: str, depth: int = 2) -> Dict:
        """Causal explanation: Why did this outcome occur?

        Returns causal chains and mechanism explanation
        """
        causes = self.get_direct_causes(effect)

        explanation = {
            "outcome": effect,
            "direct_causes": [],
            "causal_chains": [],
            "mechanism_explanation": ""
        }

        for cause in causes:
            relation = self.relations.get((cause, effect))
            if relation:
                explanation["direct_causes"].append({
                    "variable": cause,
                    "strength": relation.strength,
                    "confidence": relation.confidence,
                    "evidence": relation.evidence[:3] if relation.evidence else []
                })

        # Recursively find deeper causal chains
        if depth > 0:
            for cause in causes:
                deeper = self.explain_why(cause, depth - 1)
                for chain in deeper.get("causal_chains", []):
                    explanation["causal_chains"].append([cause] + chain)
        else:
            explanation["causal_chains"] = [[c, effect] for c in causes]

        # Generate natural language explanation
        explanation["mechanism_explanation"] = self._generate_explanation(explanation)

        return explanation

    def _topological_order_excluding(self, exclude_var: Optional[str]) -> List[str]:
        """Topological sort (excluding specified variable)

        Args:
            exclude_var: Variable to exclude from ordering (e.g., intervened variable).
                         Pass None to include all variables.
        """
        in_degree = {}
        for v in self.variables:
            if v == exclude_var:
                continue
            causes = [c for c in self.get_direct_causes(v) if c != exclude_var]
            in_degree[v] = len(causes)

        queue: deque = deque([v for v in in_degree if in_degree[v] == 0])
        order = []

        while queue:
            current = queue.popleft()
            order.append(current)

            for effect in self.get_direct_effects(current):
                if effect == exclude_var:
                    continue
                if effect in in_degree:
                    in_degree[effect] -= 1
                    if in_degree[effect] == 0:
                        queue.append(effect)

        return order

    def _abduce(self, observations: Dict) -> Dict:
        """Abduction: Infer exogenous variables (noise terms) from observed facts

        Correct implementation: U_V = V_observed - f(Pa(V))
        i.e.: exogenous variable = observed value - structural equation prediction
        """
        exogenous = {}
        for v in self.endogenous:
            if v in self.structural_equations:
                causes = self.get_direct_causes(v)
                cause_values = {c: observations.get(c, 0) for c in causes}
                predicted = self.structural_equations[v](cause_values)
                # noise = observed value - predicted value
                observed = observations.get(v, 0)
                exogenous[v] = observed - predicted
        return exogenous

    def _predict_with_exogenous(self, initial: Dict,
                                exogenous: Dict,
                                skip_vars: set = None) -> Dict:
        """Predict using given exogenous variables

        Args:
            initial: Initial world state (may contain intervened variables)
            exogenous: Inferred exogenous (noise) values
            skip_vars: Variables to skip recomputation (preserved from initial)
        """
        result = initial.copy()
        skip = skip_vars or set()

        order = self._topological_order_excluding(None)

        for v in order:
            if v in self.exogenous:
                continue
            if v in skip:
                # This variable was explicitly set (e.g., by intervention), skip recomputation
                continue
            causes = self.get_direct_causes(v)
            cause_values = {c: result.get(c, 0) for c in causes}

            if v in self.structural_equations:
                predicted = self.structural_equations[v](cause_values)
                # Add exogenous variable (noise term)
                if v in exogenous:
                    result[v] = predicted + exogenous[v]
                else:
                    result[v] = predicted

        return result

    def _generate_explanation(self, explanation: Dict) -> str:
        """Generate natural language explanation"""
        causes = explanation.get("direct_causes", [])
        if not causes:
            return f"Cannot explain the cause of {explanation['outcome']}"

        cause_strs = []
        for c in causes:
            cause_strs.append(f"{c['variable']}(strength:{c['strength']:.2f})")

        return f"The main cause of {explanation['outcome']} is " + ", ".join(cause_strs)


class CausalReasoner:
    """Causal Reasoner

    Provides high-level causal reasoning interface
    """

    def __init__(self):
        self.models: Dict[str, CausalModel] = {}
        self.active_model: Optional[str] = None

    def create_model(self, name: str) -> CausalModel:
        """Create a causal model"""
        model = CausalModel(name)
        self.models[name] = model
        if not self.active_model:
            self.active_model = name
        return model

    def get_model(self, name: Optional[str] = None) -> Optional[CausalModel]:
        """Get model"""
        name = name or self.active_model
        return self.models.get(name)

    def answer_what_if(self, intervention: Dict,
                       model_name: str = None) -> Dict:
        """Answer "what if..."

        Example: What if I increase study time?
        """
        model = self.get_model(model_name)
        if not model:
            return {"error": "No causal model available"}

        intv = Intervention(
            variable=intervention["variable"],
            value=intervention["value"],
            context=intervention.get("context", {})
        )

        return model.intervene(intv)

    def answer_why(self, effect: str,
                   model_name: str = None) -> Dict:
        """Answer "why"

        Example: Why did the exam score drop?
        """
        model = self.get_model(model_name)
        if not model:
            return {"error": "No causal model available"}

        return model.explain_why(effect)

    def answer_what_would_have(self, factual: Dict,
                               intervention: Dict,
                               model_name: str = None) -> Dict:
        """Answer "what would have happened if..."

        Counterfactual reasoning
        """
        model = self.get_model(model_name)
        if not model:
            return {"error": "No causal model available"}

        cf = Counterfactual(
            factual_world=factual,
            intervention=Intervention(
                variable=intervention["variable"],
                value=intervention["value"]
            )
        )

        return model.counterfactual(cf)


def causal_graph_to_model(
    causal_graph,
    name: str = "converted",
    default_strength: float = 1.0,
) -> CausalModel:
    """Convert a CausalGraph (discovery layer) to a CausalModel (reasoning layer).

    Bridges the architectural gap between the two graph representations:
    - CausalGraph from the discovery layer (supports undirected/bidirected edges)
    - CausalModel for SCM-based reasoning (interventions, counterfactuals)

    Only directed edges can be converted (undirected edges are skipped since
    CausalModel requires a DAG).  Edge strengths from discovery are preserved.

    Args:
        causal_graph: A CausalGraph instance from the discovery layer.
        name: Name for the new CausalModel.
        default_strength: Default strength for edges that lack a strength value.

    Returns:
        A CausalModel with the same causal structure, where each directed
        edge becomes a CausalRelation with a linear mechanism function.
    """
    from pycie.causal_discovery import (
        CausalGraph, EdgeDirection,
    )

    if not isinstance(causal_graph, CausalGraph):
        raise TypeError(
            f"Expected CausalGraph, got {type(causal_graph).__name__}"
        )

    model = CausalModel(name)

    # Mark all variables as endogenous by default
    for node in causal_graph.nodes:
        model.add_variable(node, is_exogenous=False)

    # Convert each directed edge to a CausalRelation with a linear mechanism
    for edge in causal_graph.edges:
        if edge.direction != EdgeDirection.DIRECTED:
            continue  # Skip undirected/bidirected edges

        strength = edge.strength if edge.strength is not None else default_strength
        mechanism = lambda ctx, _s=strength, _src=edge.source: _s * ctx.get(_src, 0.0)

        relation = CausalRelation(
            cause=edge.source,
            effect=edge.target,
            relation_type=CausalRelationType.DIRECT,
            strength=strength,
            confidence=edge.confidence,
            evidence=edge.evidence,
            mechanism=mechanism,
        )
        model.add_causal_relation(relation)

    # Variables with no incoming edges are exogenous
    has_incoming = set()
    for edge in causal_graph.edges:
        if edge.direction == EdgeDirection.DIRECTED:
            has_incoming.add(edge.target)
    for node in causal_graph.nodes:
        if node not in has_incoming:
            model.exogenous.add(node)
            model.endogenous.discard(node)

    return model


def model_to_causal_graph(model: CausalModel) -> "CausalGraph":
    """Export a CausalModel (reasoning layer) as a CausalGraph (discovery layer).

    Useful for serializing a reasoning model, or using graph analysis tools.

    Args:
        model: A CausalModel instance.

    Returns:
        A CausalGraph with the same causal structure.
    """
    from pycie.causal_discovery import (
        CausalGraph as DiscoveryCausalGraph, CausalEdge, EdgeDirection,
    )

    edges = []
    for (cause, effect), relation in model.relations.items():
        direction = EdgeDirection.DIRECTED if relation.relation_type == CausalRelationType.DIRECT else EdgeDirection.UNDIRECTED
        edges.append(CausalEdge(
            source=cause,
            target=effect,
            direction=direction,
            confidence=relation.confidence,
            strength=relation.strength,
            evidence=relation.evidence,
        ))

    return DiscoveryCausalGraph(
        nodes=list(model.variables),
        edges=edges,
    )


# Singleton
_causal_reasoner: Optional[CausalReasoner] = None

def get_causal_reasoner() -> CausalReasoner:
    """Get causal reasoner singleton"""
    global _causal_reasoner
    if _causal_reasoner is None:
        _causal_reasoner = CausalReasoner()
    return _causal_reasoner


__all__ = [
    'CausalModel', 'CausalReasoner', 'CausalRelation',
    'CausalRelationType', 'Intervention', 'Counterfactual',
    'get_causal_reasoner', 'causal_graph_to_model', 'model_to_causal_graph',
]