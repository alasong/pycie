"""Utility functions for causal graph analysis.

Inspired by causal-learn's graph module. Provides metrics and helpers
for comparing, validating, and manipulating CausalGraph objects.
"""

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .types import CausalGraph, CausalEdge, EdgeDirection


def _directed_edges(graph: CausalGraph) -> List[Tuple[str, str]]:
    """Return list of (source, target) pairs for directed edges."""
    return [
        (e.source, e.target)
        for e in graph.edges
        if e.direction == EdgeDirection.DIRECTED
    ]


def _skeleton_edges(graph: CausalGraph) -> Set[Tuple[str, str]]:
    """Return skeleton as a set of frozenset pairs (order-insensitive)."""
    return {frozenset((e.source, e.target)) for e in graph.edges}


def _all_node_pairs(graph: CausalGraph) -> Set[Tuple[str, str]]:
    """All unordered node pairs that could potentially have an edge."""
    nodes = graph.nodes
    pairs: Set[Tuple[str, str]] = set()
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = nodes[i], nodes[j]
            if a > b:
                a, b = b, a
            pairs.add((a, b))
    return pairs


def compute_shd(true_graph: CausalGraph, estimated_graph: CausalGraph) -> int:
    """Compute Structural Hamming Distance between two graphs.

    SHD counts the number of edge additions, deletions, and reversals
    needed to transform the estimated graph into the true graph.

    For undirected skeleton differences: +1 per missing/extra edge.
    For direction mismatches (same skeleton, wrong direction): +1 per reversal.

    Args:
        true_graph: ground truth causal graph.
        estimated_graph: estimated / predicted causal graph.

    Returns:
        Integer SHD score (lower is better).
    """
    shd = 0

    true_skel = _skeleton_edges(true_graph)
    est_skel = _skeleton_edges(estimated_graph)

    # Missing edges (present in true, absent in estimated)
    missing = true_skel - est_skel
    shd += len(missing)

    # Extra edges (present in estimated, absent in true)
    extra = est_skel - true_skel
    shd += len(extra)

    # For edges present in both, check direction mismatches
    common = true_skel & est_skel
    true_dir = _directed_edges(true_graph)
    est_dir = _directed_edges(estimated_graph)

    true_dir_set = set(true_dir)
    est_dir_set = set(est_dir)

    for pair in common:
        nodes = list(pair)
        a, b = nodes[0], nodes[1]
        # Check if direction differs
        true_fwd = (a, b) in true_dir_set
        true_rev = (b, a) in true_dir_set
        est_fwd = (a, b) in est_dir_set
        est_rev = (b, a) in est_dir_set

        # If one is directed and the other has different direction, count reversal
        if (true_fwd or true_rev) and (est_fwd or est_rev):
            if true_fwd != est_fwd:
                shd += 1

    return shd


def compute_skeleton_precision_recall(
    true_graph: CausalGraph,
    estimated_graph: CausalGraph,
) -> Tuple[float, float]:
    """Compute precision and recall on the undirected skeleton.

    Precision = |estimated skeleton ∩ true skeleton| / |estimated skeleton|
    Recall = |estimated skeleton ∩ true skeleton| / |true skeleton|

    Args:
        true_graph: ground truth causal graph.
        estimated_graph: estimated / predicted causal graph.

    Returns:
        (precision, recall) tuple. Both in [0, 1].
        Returns (0.0, 0.0) if both skeletons are empty.
    """
    true_skel = _skeleton_edges(true_graph)
    est_skel = _skeleton_edges(estimated_graph)

    tp = len(true_skel & est_skel)

    precision = tp / len(est_skel) if est_skel else 0.0
    recall = tp / len(true_skel) if true_skel else 0.0

    return precision, recall


def compute_edge_f1(
    true_graph: CausalGraph,
    estimated_graph: CausalGraph,
) -> float:
    """Compute F1 score on directed edges.

    An edge is considered a true positive only if it exists in both graphs
    AND has the same direction (DIRECTED edges must match source->target).

    F1 = 2 * precision * recall / (precision + recall)

    Args:
        true_graph: ground truth causal graph.
        estimated_graph: estimated / predicted causal graph.

    Returns:
        F1 score in [0, 1]. Returns 0.0 if no edges in either graph.
    """
    true_dir = set(_directed_edges(true_graph))
    est_dir = set(_directed_edges(estimated_graph))

    tp = len(true_dir & est_dir)

    precision = tp / len(est_dir) if est_dir else 0.0
    recall = tp / len(true_dir) if true_dir else 0.0

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def to_adjacency_matrix(graph: CausalGraph) -> np.ndarray:
    """Export graph as a binary numpy adjacency matrix.

    Matrix entry [i, j] encodes:
    - 1 if there is a directed edge i -> j
    - 0.5 if there is an undirected edge i - j (both [i,j] and [j,i])
    - 0 otherwise

    Args:
        graph: the causal graph.

    Returns:
        N x N numpy array where N = len(graph.nodes).
    """
    n = len(graph.nodes)
    node_idx = {node: i for i, node in enumerate(graph.nodes)}
    matrix = np.zeros((n, n))

    for edge in graph.edges:
        i = node_idx[edge.source]
        j = node_idx[edge.target]
        if edge.direction == EdgeDirection.DIRECTED:
            matrix[i, j] = 1
        elif edge.direction == EdgeDirection.UNDIRECTED:
            matrix[i, j] = 0.5
            matrix[j, i] = 0.5
        elif edge.direction == EdgeDirection.BIDIRECTED:
            matrix[i, j] = 1
            matrix[j, i] = 1

    return matrix


def from_adjacency_matrix(
    matrix: np.ndarray,
    node_names: List[str],
) -> CausalGraph:
    """Create a CausalGraph from a numpy adjacency matrix.

    Matrix interpretation:
    - matrix[i, j] > 0.5 and matrix[j, i] <= 0.5 → directed i -> j
    - matrix[i, j] == 0.5 and matrix[j, i] == 0.5 → undirected i - j
    - matrix[i, j] > 0.5 and matrix[j, i] > 0.5 → bidirected i <-> j
    - matrix[i, j] == 0 → no edge

    Args:
        matrix: N x N adjacency matrix.
        node_names: list of node names corresponding to matrix indices.

    Returns:
        A new CausalGraph instance.

    Raises:
        ValueError: if matrix is not square or node_names length mismatches.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Adjacency matrix must be square")
    n = matrix.shape[0]
    if len(node_names) != n:
        raise ValueError(
            f"node_names length ({len(node_names)}) must match matrix size ({n})"
        )

    edges: List[CausalEdge] = []
    seen: Set[Tuple[int, int]] = set()

    for i in range(n):
        for j in range(n):
            if (i, j) in seen:
                continue
            val_ij = matrix[i, j]
            val_ji = matrix[j, i]

            if val_ij == 0 and val_ji == 0:
                continue

            if val_ij > 0.5 and val_ji <= 0.5:
                # Directed i -> j
                edges.append(CausalEdge(
                    source=node_names[i], target=node_names[j],
                    direction=EdgeDirection.DIRECTED,
                ))
                seen.add((i, j))
                seen.add((j, i))
            elif val_ji > 0.5 and val_ij <= 0.5:
                # Directed j -> i
                edges.append(CausalEdge(
                    source=node_names[j], target=node_names[i],
                    direction=EdgeDirection.DIRECTED,
                ))
                seen.add((j, i))
            elif val_ij == 0.5 and val_ji == 0.5:
                # Undirected
                edges.append(CausalEdge(
                    source=node_names[i], target=node_names[j],
                    direction=EdgeDirection.UNDIRECTED,
                ))
                seen.add((i, j))
                seen.add((j, i))
            elif val_ij > 0.5 and val_ji > 0.5:
                # Bidirected
                edges.append(CausalEdge(
                    source=node_names[i], target=node_names[j],
                    direction=EdgeDirection.BIDIRECTED,
                ))
                seen.add((i, j))
                seen.add((j, i))

    return CausalGraph(nodes=list(node_names), edges=edges)


def is_dag(graph: CausalGraph) -> bool:
    """Check if the directed part of the graph is a DAG (no directed cycles).

    Uses Kahn's algorithm (BFS-based topological sort) on directed edges only.
    Undirected and bidirected edges are ignored for the cycle check.

    Args:
        graph: the causal graph to check.

    Returns:
        True if the directed subgraph is acyclic, False otherwise.
    """
    nodes = set(graph.nodes)
    in_degree: Dict[str, int] = {node: 0 for node in nodes}
    adj: Dict[str, Set[str]] = {node: set() for node in nodes}

    for edge in graph.edges:
        if edge.direction == EdgeDirection.DIRECTED:
            adj[edge.source].add(edge.target)
            in_degree[edge.target] += 1

    queue: deque[str] = deque(n for n in nodes if in_degree[n] == 0)
    visited = 0

    while queue:
        node = queue.popleft()
        visited += 1
        for neighbor in adj[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    return visited == len(nodes)


def markov_blanket(graph: CausalGraph, node: str) -> Set[str]:
    """Find the Markov blanket of a node.

    The Markov blanket consists of:
    - Parents: nodes with directed edges INTO this node
    - Children: nodes with directed edges OUT OF this node
    - Spouses: parents of the node's children (other than the node itself)

    Args:
        graph: the causal graph.
        node: the target node.

    Returns:
        Set of node names forming the Markov blanket.
        Empty set if the node is not in the graph.

    Raises:
        ValueError: if node is not in the graph.
    """
    if node not in graph.nodes:
        raise ValueError(f"Node '{node}' not found in graph")

    parents = graph.get_directed_neighbors(node, outgoing=False)
    children = graph.get_directed_neighbors(node, outgoing=True)

    # Spouses: parents of children (excluding the node itself)
    spouses: Set[str] = set()
    for child in children:
        child_parents = graph.get_directed_neighbors(child, outgoing=False)
        spouses.update(child_parents)
    spouses.discard(node)

    blanket = parents | children | spouses
    blanket.discard(node)
    return blanket
