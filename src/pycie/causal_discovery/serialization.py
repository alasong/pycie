"""Serialization utilities for CausalGraph.

Provides save/load to JSON files and dict conversion for API responses.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from .types import CausalGraph, CausalEdge, EdgeDirection


# Current serialization format version
SERIALIZATION_VERSION = "1.0.0"


def graph_to_dict(graph: CausalGraph) -> Dict[str, Any]:
    """Serialize a CausalGraph to a plain dict.

    Suitable for JSON serialization or API responses.

    Args:
        graph: The CausalGraph instance to serialize.

    Returns:
        A dictionary representation of the graph.
    """
    return {
        "version": SERIALIZATION_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "discovery_method": graph.discovery_method,
        "discovery_params": graph.discovery_params,
        "validated": graph.validated,
        "validation_score": graph.validation_score,
        "nodes": list(graph.nodes),
        "edges": [
            {
                "source": edge.source,
                "target": edge.target,
                "direction": edge.direction.value,
                "confidence": edge.confidence,
                "orientation_confidence": edge.orientation_confidence,
                "strength": edge.strength,
                "strength_ci": edge.strength_ci,
                "discovery_method": edge.discovery_method,
                "evidence": edge.evidence,
            }
            for edge in graph.edges
        ],
    }


def dict_to_graph(data: Dict[str, Any]) -> CausalGraph:
    """Deserialize a CausalGraph from a dict.

    Args:
        data: Dictionary produced by ``graph_to_dict``.

    Returns:
        A new CausalGraph instance.

    Raises:
        ValueError: If required fields are missing or data is invalid.
    """
    if "nodes" not in data or "edges" not in data:
        raise ValueError("Serialized data must contain 'nodes' and 'edges' fields")

    # Reconstruct edges
    edges: list[CausalEdge] = []
    for edge_data in data["edges"]:
        direction = EdgeDirection(edge_data["direction"])
        edges.append(
            CausalEdge(
                source=edge_data["source"],
                target=edge_data["target"],
                direction=direction,
                confidence=edge_data.get("confidence", 1.0),
                orientation_confidence=edge_data.get("orientation_confidence", 0.5),
                strength=edge_data.get("strength"),
                strength_ci=tuple(edge_data["strength_ci"])
                if edge_data.get("strength_ci")
                else None,
                discovery_method=edge_data.get("discovery_method", "unknown"),
                evidence=edge_data.get("evidence", []),
            )
        )

    return CausalGraph(
        nodes=list(data["nodes"]),
        edges=edges,
        discovery_method=data.get("discovery_method", "unknown"),
        discovery_params=data.get("discovery_params", {}),
        validated=data.get("validated", False),
        validation_score=data.get("validation_score", 0.0),
    )


def save_graph(graph: CausalGraph, path: str) -> None:
    """Save a CausalGraph to a JSON file.

    Args:
        graph: The CausalGraph instance to save.
        path: File path to write to (creates parent directories if needed).
    """
    data = graph_to_dict(graph)
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_graph(path: str) -> CausalGraph:
    """Load a CausalGraph from a JSON file.

    Args:
        path: File path to read from.

    Returns:
        A new CausalGraph instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file content is not a valid serialized CausalGraph.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Graph file not found: {path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return dict_to_graph(data)
