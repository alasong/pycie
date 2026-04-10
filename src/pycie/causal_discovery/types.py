"""Core data types for causal discovery.

Defines causal graph, discovery result, causal effect and other core data structures.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Any
from enum import Enum
import numpy as np
from scipy import stats


class EdgeMark(Enum):
    """Edge endpoint marks used in PAGs (Partial Ancestral Graphs) for FCI output.

    Each edge has two endpoint marks, one for each side.
    - ARROW: -> (directed endpoint, e.g., A -> B)
    - TAIL: - (tail endpoint, e.g., A - B in undirected)
    - CIRCLE: o (uncertain/ambiguous, e.g., A o-o B or A o-> B)
    """
    ARROW = ">"     # Arrow endpoint (directed)
    TAIL = "-"      # Tail endpoint (undirected)
    CIRCLE = "o"    # Circle endpoint (uncertain orientation, FCI)


class EdgeDirection(Enum):
    """Edge direction types."""
    DIRECTED = "directed"      # A -> B (determined direction)
    UNDIRECTED = "undirected"  # A - B (direction uncertain)
    BIDIRECTED = "bidirected"  # A <-> B (bidirectional, possible confounding)


@dataclass
class CausalEdge:
    """Causal edge between two nodes."""
    source: str                    # Source node
    target: str                    # Target node
    direction: EdgeDirection       # Direction type
    confidence: float = 1.0        # Confidence that edge exists [0, 1]
    orientation_confidence: float = 0.5  # Direction confidence [0, 1]

    # Causal parameters
    strength: Optional[float] = None  # Causal strength
    strength_ci: Optional[Tuple[float, float]] = None  # Confidence interval

    # Metadata
    discovery_method: str = "unknown"  # Discovery method
    evidence: List[str] = field(default_factory=list)  # Evidence sources

    def __hash__(self) -> int:
        return hash((self.source, self.target, self.direction))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalEdge):
            return False
        return (self.source == other.source and
                self.target == other.target and
                self.direction == other.direction)


@dataclass
class CausalGraph:
    """Causal graph structure.

    Represents a network of causal relationships discovered from data.
    """
    nodes: List[str]                         # All nodes
    edges: List[CausalEdge]                  # All edges

    # Graph structure cache
    _adjacency: Dict[str, Set[str]] = field(default_factory=dict, repr=False)
    _edge_index: Dict[Tuple[str, str], CausalEdge] = field(default_factory=dict, repr=False)

    # Metadata
    discovery_method: str = "unknown"
    discovery_params: Dict[str, Any] = field(default_factory=dict)
    validated: bool = False
    validation_score: float = 0.0

    def __post_init__(self):
        """Build indices after initialization."""
        self._build_indices()

    def _build_indices(self):
        """Build adjacency list and edge index."""
        self._adjacency.clear()
        self._edge_index.clear()

        for node in self.nodes:
            self._adjacency[node] = set()

        for edge in self.edges:
            # Directed edges also need bidirectional adjacency (for path finding)
            self._adjacency[edge.source].add(edge.target)
            self._adjacency[edge.target].add(edge.source)
            self._edge_index[(edge.source, edge.target)] = edge

    def has_edge(self, source: str, target: str) -> bool:
        """Check if an edge exists."""
        return (source, target) in self._edge_index or \
               (target, source) in self._edge_index

    def get_edge(self, source: str, target: str) -> Optional[CausalEdge]:
        """Get edge between two nodes."""
        if (source, target) in self._edge_index:
            return self._edge_index[(source, target)]
        if (target, source) in self._edge_index:
            edge = self._edge_index[(target, source)]
            # Return reversed edge
            return CausalEdge(
                source=target, target=source,
                direction=edge.direction,
                confidence=edge.confidence
            )
        return None

    def get_neighbors(self, node: str) -> Set[str]:
        """Get neighbors of a node."""
        return self._adjacency.get(node, set())

    def get_directed_neighbors(self, node: str, outgoing: bool = True) -> Set[str]:
        """Get directed neighbors.

        Args:
            node: Node name.
            outgoing: True for outgoing edge neighbors, False for incoming.
        """
        neighbors = set()
        for edge in self.edges:
            if outgoing and edge.source == node and edge.direction == EdgeDirection.DIRECTED:
                neighbors.add(edge.target)
            elif not outgoing and edge.target == node and edge.direction == EdgeDirection.DIRECTED:
                neighbors.add(edge.source)
        return neighbors

    def get_descendants(self, node: str) -> Set[str]:
        """Get all descendants of a node (BFS following outgoing directed edges)."""
        descendants: Set[str] = set()
        queue: deque[str] = deque(self.get_directed_neighbors(node, outgoing=True))
        while queue:
            current = queue.popleft()
            if current not in descendants:
                descendants.add(current)
                queue.extend(self.get_directed_neighbors(current, outgoing=True))
        return descendants

    def get_ancestors(self, node: str) -> Set[str]:
        """Get all ancestors of a node (BFS following incoming directed edges)."""
        ancestors: Set[str] = set()
        queue: deque[str] = deque(self.get_directed_neighbors(node, outgoing=False))
        while queue:
            current = queue.popleft()
            if current not in ancestors:
                ancestors.add(current)
                queue.extend(self.get_directed_neighbors(current, outgoing=False))
        return ancestors

    def find_all_paths(
        self,
        source: str,
        target: str,
        exclude: Set[str] = set(),
        max_depth: int = 10,
    ) -> List[List[str]]:
        """Find all undirected paths from source to target (DFS).

        Args:
            source: starting node.
            target: destination node.
            exclude: nodes that must not appear in any path.
            max_depth: maximum number of edges to traverse.
        """
        if source == target:
            return [[source]]

        if max_depth <= 0:
            return []

        all_paths: List[List[str]] = []
        visited: Set[str] = set(exclude) | {source}

        def dfs(current: str, path: List[str], depth: int) -> None:
            if depth <= 0:
                return
            for neighbor in self.get_neighbors(current):
                if neighbor in visited:
                    continue
                if neighbor == target:
                    all_paths.append(path + [neighbor])
                else:
                    visited.add(neighbor)
                    dfs(neighbor, path + [neighbor], depth - 1)
                    visited.remove(neighbor)

        dfs(source, [source], max_depth)
        return all_paths

    def add_edge(self, edge: CausalEdge):
        """Add an edge to the graph."""
        if edge.source not in self.nodes:
            self.nodes.append(edge.source)
        if edge.target not in self.nodes:
            self.nodes.append(edge.target)

        self.edges.append(edge)
        self._build_indices()  # Rebuild indices

    def remove_edge(self, source: str, target: str):
        """Remove an edge from the graph."""
        self.edges = [e for e in self.edges
                      if not (e.source == source and e.target == target) and
                         not (e.source == target and e.target == source)]
        self._build_indices()

    def to_adjacency_matrix(self) -> np.ndarray:
        """Convert to adjacency matrix."""
        n = len(self.nodes)
        node_index = {node: i for i, node in enumerate(self.nodes)}
        matrix = np.zeros((n, n))

        for edge in self.edges:
            i = node_index[edge.source]
            j = node_index[edge.target]
            if edge.direction == EdgeDirection.DIRECTED:
                matrix[i, j] = edge.strength if edge.strength else 1.0
            elif edge.direction == EdgeDirection.UNDIRECTED:
                matrix[i, j] = 0.5  # Undirected edge
                matrix[j, i] = 0.5
            elif edge.direction == EdgeDirection.BIDIRECTED:
                matrix[i, j] = 1.0
                matrix[j, i] = 1.0

        return matrix


@dataclass
class IndependenceTestResult:
    """Conditional independence test result."""
    x: str                          # Variable X
    y: str                          # Variable Y
    z: List[str]                    # Conditioning set Z

    independent: bool               # Whether independent
    p_value: float                  # p-value
    test_statistic: float           # Test statistic
    test_method: str                # Test method

    # Optional information
    partial_correlation: Optional[float] = None
    mutual_information: Optional[float] = None

    def __repr__(self):
        return f"IndependenceTestResult({self.x} _|_ {self.y} | {self.z}: p={self.p_value:.4f}, independent={self.independent})"


@dataclass
class DiscoveryResult:
    """Causal discovery result."""
    graph: CausalGraph              # Discovered causal graph

    # Discovery process info
    independence_tests: List[IndependenceTestResult] = field(default_factory=list)
    skeleton_edges: int = 0         # Number of skeleton edges
    oriented_edges: int = 0         # Number of oriented edges

    # Algorithm parameters
    method: str = "PC"
    alpha: float = 0.05             # Significance level
    max_depth: int = 3              # Maximum conditioning set size

    # Performance metrics
    execution_time: float = 0.0
    num_tests: int = 0

    def summary(self) -> str:
        """Generate summary string."""
        return (
            f"Causal Discovery Summary:\n"
            f"  Method: {self.method}\n"
            f"  Significance level: {self.alpha}\n"
            f"  Nodes: {len(self.graph.nodes)}\n"
            f"  Edges: {len(self.graph.edges)}\n"
            f"  Oriented: {self.oriented_edges}/{self.skeleton_edges}\n"
            f"  Independence tests: {self.num_tests}\n"
            f"  Execution time: {self.execution_time:.2f}s"
        )


@dataclass
class AdjustmentSet:
    """Adjustment set for causal effect identification."""
    variables: List[str]            # Adjustment variable list

    # Validation info
    satisfies_backdoor: bool        # Whether backdoor criterion is satisfied
    satisfies_frontdoor: bool       # Whether frontdoor criterion is satisfied

    # Effect info
    estimated_effect: Optional[float] = None
    confidence_interval: Optional[Tuple[float, float]] = None

    # Metadata
    identification_method: str = "backdoor"
    minimal: bool = True            # Whether minimal adjustment set


@dataclass
class CausalEffect:
    """Causal effect estimate."""
    treatment: str                  # Treatment variable
    outcome: str                    # Outcome variable

    # Effect values
    estimate: float                 # Estimate
    standard_error: float           # Standard error
    confidence_interval: Tuple[float, float]  # Confidence interval

    # Identification method
    identification_method: str      # 'backdoor', 'frontdoor', 'iv'
    adjustment_set: Optional[AdjustmentSet] = None

    # Validation
    sensitivity_score: float = 0.0  # Sensitivity analysis score
    robust: bool = False            # Whether robust

    # Metadata
    estimation_method: str = "MLE"
    sample_size: int = 0

    def __repr__(self):
        ci_low, ci_high = self.confidence_interval
        return f"CausalEffect(do({self.treatment}) -> {self.outcome}): {self.estimate:.3f} [{ci_low:.3f}, {ci_high:.3f}]"

    def is_significant(self, alpha: float = 0.05) -> bool:
        """Check whether the causal effect is statistically significant."""
        ci_low, ci_high = self.confidence_interval
        if ci_low > 0 or ci_high < 0:
            return True  # Confidence interval does not contain 0
        # Use z-value test
        z_value = stats.norm.ppf(1 - alpha / 2)
        if self.standard_error and self.standard_error > 0:
            return abs(self.estimate) > z_value * self.standard_error
        return abs(self.estimate) > 0.1
