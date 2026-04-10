"""Tests for causal graph serialization (save/load, dict conversion)."""

import json
import os
import tempfile
from pathlib import Path

import pytest

from pycie.causal_discovery.types import (
    CausalGraph,
    CausalEdge,
    EdgeDirection,
)
from pycie.causal_discovery.serialization import (
    graph_to_dict,
    dict_to_graph,
    save_graph,
    load_graph,
    SERIALIZATION_VERSION,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_dag():
    """X -> Y -> Z"""
    return CausalGraph(
        nodes=["X", "Y", "Z"],
        edges=[
            CausalEdge(source="X", target="Y", direction=EdgeDirection.DIRECTED,
                       confidence=0.9, strength=0.5,
                       discovery_method="pc", evidence=["data"]),
            CausalEdge(source="Y", target="Z", direction=EdgeDirection.DIRECTED,
                       confidence=0.8, strength=0.3),
        ],
        discovery_method="pc",
        discovery_params={"alpha": 0.05, "max_depth": 2},
        validated=True,
        validation_score=0.85,
    )


@pytest.fixture
def mixed_edge_types_graph():
    """Graph with DIRECTED, UNDIRECTED, and BIDIRECTED edges."""
    return CausalGraph(
        nodes=["A", "B", "C", "D"],
        edges=[
            CausalEdge(source="A", target="B", direction=EdgeDirection.DIRECTED,
                       confidence=1.0),
            CausalEdge(source="B", target="C", direction=EdgeDirection.UNDIRECTED,
                       confidence=0.6, orientation_confidence=0.3),
            CausalEdge(source="A", target="D", direction=EdgeDirection.BIDIRECTED,
                       confidence=0.7),
        ],
        discovery_method="stable-pc",
        validated=False,
        validation_score=0.0,
    )


@pytest.fixture
def empty_graph():
    """Graph with no edges."""
    return CausalGraph(
        nodes=["X", "Y"],
        edges=[],
        discovery_method="manual",
    )


# ---------------------------------------------------------------------------
# graph_to_dict
# ---------------------------------------------------------------------------

class TestGraphToDict:
    def test_basic_structure(self, simple_dag):
        data = graph_to_dict(simple_dag)
        assert "version" in data
        assert "timestamp" in data
        assert "nodes" in data
        assert "edges" in data
        assert "discovery_method" in data
        assert "validated" in data
        assert "validation_score" in data

    def test_version(self, simple_dag):
        data = graph_to_dict(simple_dag)
        assert data["version"] == SERIALIZATION_VERSION

    def test_nodes_preserved(self, simple_dag):
        data = graph_to_dict(simple_dag)
        assert data["nodes"] == ["X", "Y", "Z"]

    def test_edge_fields(self, simple_dag):
        data = graph_to_dict(simple_dag)
        edge = data["edges"][0]
        assert edge["source"] == "X"
        assert edge["target"] == "Y"
        assert edge["direction"] == "directed"
        assert edge["confidence"] == 0.9
        assert edge["strength"] == 0.5
        assert edge["discovery_method"] == "pc"
        assert edge["evidence"] == ["data"]

    def test_all_edge_types(self, mixed_edge_types_graph):
        data = graph_to_dict(mixed_edge_types_graph)
        directions = {e["direction"] for e in data["edges"]}
        assert "directed" in directions
        assert "undirected" in directions
        assert "bidirected" in directions

    def test_serializable(self, simple_dag):
        """Dict output must be JSON-serializable."""
        data = graph_to_dict(simple_dag)
        json_str = json.dumps(data)
        assert isinstance(json_str, str)

    def test_empty_graph(self, empty_graph):
        data = graph_to_dict(empty_graph)
        assert data["nodes"] == ["X", "Y"]
        assert data["edges"] == []

    def test_null_fields(self, simple_dag):
        """Edge without strength_ci should serialize as null."""
        data = graph_to_dict(simple_dag)
        # Neither edge has strength_ci set in the fixture
        for edge in data["edges"]:
            assert edge["strength_ci"] is None


# ---------------------------------------------------------------------------
# dict_to_graph
# ---------------------------------------------------------------------------

class TestDictToGraph:
    def test_roundtrip_simple(self, simple_dag):
        data = graph_to_dict(simple_dag)
        restored = dict_to_graph(data)
        assert restored.nodes == simple_dag.nodes
        assert len(restored.edges) == len(simple_dag.edges)
        assert restored.discovery_method == simple_dag.discovery_method
        assert restored.discovery_params == simple_dag.discovery_params
        assert restored.validated == simple_dag.validated
        assert restored.validation_score == simple_dag.validation_score

    def test_roundtrip_edge_values(self, simple_dag):
        data = graph_to_dict(simple_dag)
        restored = dict_to_graph(data)
        orig_edge = simple_dag.edges[0]
        rest_edge = restored.edges[0]
        assert rest_edge.source == orig_edge.source
        assert rest_edge.target == orig_edge.target
        assert rest_edge.direction == orig_edge.direction
        assert rest_edge.confidence == orig_edge.confidence
        assert rest_edge.strength == orig_edge.strength
        assert rest_edge.evidence == orig_edge.evidence

    def test_roundtrip_all_edge_types(self, mixed_edge_types_graph):
        data = graph_to_dict(mixed_edge_types_graph)
        restored = dict_to_graph(data)
        orig_dirs = {e.direction for e in mixed_edge_types_graph.edges}
        rest_dirs = {e.direction for e in restored.edges}
        assert orig_dirs == rest_dirs

    def test_roundtrip_empty_graph(self, empty_graph):
        data = graph_to_dict(empty_graph)
        restored = dict_to_graph(data)
        assert restored.nodes == empty_graph.nodes
        assert restored.edges == []

    def test_missing_nodes_raises(self):
        with pytest.raises(ValueError, match="nodes"):
            dict_to_graph({"edges": []})

    def test_missing_edges_raises(self):
        with pytest.raises(ValueError, match="edges"):
            dict_to_graph({"nodes": ["X"]})

    def test_invalid_direction_raises(self):
        with pytest.raises(ValueError):
            dict_to_graph({
                "nodes": ["X"],
                "edges": [{"source": "X", "target": "Y", "direction": "invalid"}],
            })

    def test_default_values_for_missing_optional_fields(self):
        """Missing optional edge fields should get defaults."""
        data = {
            "nodes": ["A", "B"],
            "edges": [{"source": "A", "target": "B", "direction": "directed"}],
        }
        g = dict_to_graph(data)
        assert g.edges[0].confidence == 1.0
        assert g.edges[0].orientation_confidence == 0.5
        assert g.edges[0].strength is None
        assert g.edges[0].evidence == []

    def test_graph_has_edge(self):
        data = graph_to_dict(CausalGraph(
            nodes=["A", "B"],
            edges=[CausalEdge(source="A", target="B",
                              direction=EdgeDirection.DIRECTED)],
        ))
        g = dict_to_graph(data)
        assert g.has_edge("A", "B")

    def test_graph_get_edge(self):
        data = graph_to_dict(CausalGraph(
            nodes=["A", "B"],
            edges=[CausalEdge(source="A", target="B",
                              direction=EdgeDirection.DIRECTED, strength=0.42)],
        ))
        g = dict_to_graph(data)
        edge = g.get_edge("A", "B")
        assert edge is not None
        assert edge.strength == 0.42

    def test_strength_ci_roundtrip(self):
        g = CausalGraph(
            nodes=["A", "B"],
            edges=[CausalEdge(
                source="A", target="B", direction=EdgeDirection.DIRECTED,
                strength=0.5, strength_ci=(0.3, 0.7),
            )],
        )
        data = graph_to_dict(g)
        restored = dict_to_graph(data)
        assert restored.edges[0].strength_ci == (0.3, 0.7)


# ---------------------------------------------------------------------------
# save_graph / load_graph
# ---------------------------------------------------------------------------

class TestSaveLoadGraph:
    def test_roundtrip_file(self, simple_dag):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_graph(simple_dag, path)
            restored = load_graph(path)
            assert restored.nodes == simple_dag.nodes
            assert len(restored.edges) == len(simple_dag.edges)
            assert restored.discovery_method == simple_dag.discovery_method
            assert restored.validated == simple_dag.validated
        finally:
            os.unlink(path)

    def test_creates_parent_dirs(self, simple_dag):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "nested", "deep", "graph.json")
            save_graph(simple_dag, path)
            assert os.path.exists(path)
            restored = load_graph(path)
            assert restored.nodes == simple_dag.nodes

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_graph("/nonexistent/path/graph.json")

    def test_invalid_json(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            f.write("not json {{{")
            path = f.name
        try:
            with pytest.raises(json.JSONDecodeError):
                load_graph(path)
        finally:
            os.unlink(path)

    def test_missing_required_fields_in_file(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            json.dump({"foo": "bar"}, f)
            path = f.name
        try:
            with pytest.raises(ValueError, match="nodes"):
                load_graph(path)
        finally:
            os.unlink(path)

    def test_all_edge_types_via_file(self, mixed_edge_types_graph):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_graph(mixed_edge_types_graph, path)
            restored = load_graph(path)
            orig_dirs = {e.direction for e in mixed_edge_types_graph.edges}
            rest_dirs = {e.direction for e in restored.edges}
            assert orig_dirs == rest_dirs
        finally:
            os.unlink(path)

    def test_json_content_is_valid(self, simple_dag):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_graph(simple_dag, path)
            with open(path) as f:
                data = json.load(f)
            assert data["version"] == SERIALIZATION_VERSION
            assert data["discovery_method"] == "pc"
        finally:
            os.unlink(path)
