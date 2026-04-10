"""Synthetic data generators for causal inference testing.

Generate data from known DAGs with specified structural equations,
useful for validating causal discovery and estimation methods.
"""

from collections import deque
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union

from .types import CausalGraph, CausalEdge, EdgeDirection


def generate_linear_data(
    n: int,
    dag: Union[CausalGraph, Dict[str, List[str]]],
    effects: Optional[Dict[Tuple[str, str], float]] = None,
    noise_std: float = 1.0,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate synthetic linear data from a known DAG.

    Each variable is generated as a linear combination of its parents
    plus Gaussian noise::

        X_j = sum(beta_ij * X_i for i in parents(j)) + noise

    Args:
        n: number of samples.
        dag: causal graph or adjacency dict mapping parent -> [children].
        effects: edge effect sizes. Keys are (source, target) tuples.
            Defaults to 1.0 for every edge in the DAG.
        noise_std: standard deviation of the Gaussian noise term.
        seed: random seed for reproducibility.

    Returns:
        DataFrame with one column per node.

    Example:
        >>> graph = CausalGraph(nodes=['X', 'Y'], edges=[
        ...     CausalEdge('X', 'Y', EdgeDirection.DIRECTED)])
        >>> data = generate_linear_data(1000, graph, effects={('X', 'Y'): 0.5})
        >>> # Y ≈ 0.5 * X + noise
    """
    rng = np.random.default_rng(seed)

    # Normalize DAG to adjacency dict (parent -> [children])
    adjacency: Dict[str, List[str]] = {}
    all_nodes: List[str] = []

    if isinstance(dag, CausalGraph):
        all_nodes = list(dag.nodes)
        for node in all_nodes:
            adjacency[node] = []
        for edge in dag.edges:
            if edge.direction == EdgeDirection.DIRECTED:
                adjacency.setdefault(edge.source, []).append(edge.target)
                # Ensure target node is in adjacency
                adjacency.setdefault(edge.target, [])
    else:
        adjacency = {k: list(v) for k, v in dag.items()}
        all_nodes = list(adjacency.keys())
        for children in adjacency.values():
            for child in children:
                if child not in adjacency:
                    adjacency[child] = []
        # Rebuild all_nodes to include children not in keys
        all_nodes = sorted(adjacency.keys())

    # Default effects: 1.0 for every edge
    if effects is None:
        effects = {}
        for parent, children in adjacency.items():
            for child in children:
                effects[(parent, child)] = 1.0

    # Topological sort for data generation
    in_degree = {node: 0 for node in all_nodes}
    for parent, children in adjacency.items():
        for child in children:
            in_degree[child] = in_degree.get(child, 0) + 1

    queue: deque = deque(sorted(node for node in all_nodes if in_degree.get(node, 0) == 0))
    topo_order = []
    while queue:
        node = queue.popleft()
        topo_order.append(node)
        for child in adjacency.get(node, []):
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    # Handle potential cycles (shouldn't happen for valid DAG)
    if len(topo_order) != len(all_nodes):
        # Fall back to sorted node list if cycle detected
        topo_order = sorted(all_nodes)

    # Build parent lookup: child -> [(parent, effect_size), ...]
    parents: Dict[str, List[Tuple[str, float]]] = {node: [] for node in all_nodes}
    for parent, children in adjacency.items():
        for child in children:
            effect_size = effects.get((parent, child), 1.0)
            parents[child].append((parent, effect_size))

    # Generate data in topological order
    data = {}
    for node in topo_order:
        noise = rng.standard_normal(n) * noise_std
        if not parents[node]:
            data[node] = noise
        else:
            value = noise.copy()
            for parent_name, beta in parents[node]:
                value += beta * data[parent_name]
            data[node] = value

    return pd.DataFrame(data)
