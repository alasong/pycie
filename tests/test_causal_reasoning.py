"""Causal reasoning module tests (SCM, intervention, counterfactuals)."""

import pytest
from pycie.causal_reasoning import (
    CausalModel, CausalReasoner, CausalRelation,
    CausalRelationType, Intervention, Counterfactual,
    get_causal_reasoner, causal_graph_to_model, model_to_causal_graph
)
from pycie.causal_discovery import (
    CausalGraph, CausalEdge, EdgeDirection,
)


class TestCausalModel:
    """Tests for CausalModel (SCM)."""

    def test_add_variable(self):
        """Test variable addition."""
        model = CausalModel("test")
        model.add_variable("X")
        assert "X" in model.variables
        assert "X" in model.endogenous

    def test_add_exogenous_variable(self):
        """Test exogenous variable addition."""
        model = CausalModel("test")
        model.add_variable("U", is_exogenous=True)
        assert "U" in model.variables
        assert "U" in model.exogenous

    def test_add_causal_relation_basic(self):
        """Test basic causal relation addition."""
        model = CausalModel("test")
        relation = CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5
        )
        model.add_causal_relation(relation)

        assert "X" in model.variables
        assert "Y" in model.variables
        assert ("X", "Y") in model.relations
        assert "Y" in model.causal_graph["X"]

    def test_add_causal_relation_with_mechanism(self):
        """Test causal relation with mechanism function."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5,
            mechanism=lambda c: 0.5 * c.get("X", 0)
        ))

        assert "Y" in model.structural_equations

    def test_cycle_detection_direct(self):
        """Test that direct cycles are detected."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=1.0
        ))
        with pytest.raises(ValueError, match="cycle"):
            model.add_causal_relation(CausalRelation(
                cause="Y", effect="X",
                relation_type=CausalRelationType.DIRECT, strength=1.0
            ))

    def test_cycle_detection_indirect(self):
        """Test that indirect cycles are detected."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=1.0
        ))
        model.add_causal_relation(CausalRelation(
            cause="Y", effect="Z",
            relation_type=CausalRelationType.DIRECT, strength=1.0
        ))
        with pytest.raises(ValueError, match="cycle"):
            model.add_causal_relation(CausalRelation(
                cause="Z", effect="X",
                relation_type=CausalRelationType.DIRECT, strength=1.0
            ))

    def test_get_direct_causes_and_effects(self):
        """Test direct cause/effect queries."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.5
        ))
        model.add_causal_relation(CausalRelation(
            cause="Z", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.3
        ))

        assert "X" in model.get_direct_causes("Y")
        assert "Z" in model.get_direct_causes("Y")
        assert "Y" in model.get_direct_effects("X")

    def test_get_ancestors_and_descendants(self):
        """Test ancestor/descendant queries."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.5
        ))
        model.add_causal_relation(CausalRelation(
            cause="Y", effect="Z",
            relation_type=CausalRelationType.DIRECT, strength=0.3
        ))

        ancestors = model.get_ancestors("Z")
        assert "Y" in ancestors
        assert "X" in ancestors

        descendants = model.get_descendants("X")
        assert "Y" in descendants
        assert "Z" in descendants

    def test_find_path(self):
        """Test causal path finding."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.5
        ))
        model.add_causal_relation(CausalRelation(
            cause="Y", effect="Z",
            relation_type=CausalRelationType.DIRECT, strength=0.3
        ))

        path = model.find_path("X", "Z")
        assert path is not None
        assert path == ["X", "Y", "Z"]

    def test_find_path_no_path(self):
        """Test path finding when no path exists."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.5
        ))

        path = model.find_path("Y", "X")
        assert path is None

    def test_find_all_paths(self):
        """Test finding all causal paths."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.5
        ))
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Z",
            relation_type=CausalRelationType.DIRECT, strength=0.3
        ))
        model.add_causal_relation(CausalRelation(
            cause="Y", effect="W",
            relation_type=CausalRelationType.DIRECT, strength=0.4
        ))
        model.add_causal_relation(CausalRelation(
            cause="Z", effect="W",
            relation_type=CausalRelationType.DIRECT, strength=0.2
        ))

        paths = model.find_all_paths("X", "W")
        assert len(paths) >= 2

    def test_intervene_with_mechanism(self, scm_with_equations):
        """Test intervention with structural equations."""
        model = scm_with_equations
        result = model.intervene(Intervention("X", 10))

        assert result["X"] == 10
        assert result["Y"] == 5.0  # 0.5 * 10
        assert result["Z"] == 1.5  # 0.3 * 5.0

    def test_intervene_variable_not_found(self, scm_with_equations):
        """Test intervention on non-existent variable."""
        model = scm_with_equations
        with pytest.raises(ValueError):
            model.intervene(Intervention("nonexistent", 10))

    def test_intervene_without_mechanism_raises(self):
        """Test that intervene without mechanism raises ValueError."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.5
            # No mechanism
        ))
        with pytest.raises(ValueError, match="structural equation"):
            model.intervene(Intervention("X", 10))

    def test_compute_total_effect_via_intervention(self, scm_with_equations):
        """Test total effect computation through intervention simulation."""
        model = scm_with_equations
        effect = model.compute_total_effect("X", "Z", low_value=0, high_value=10)

        # do(X=10) -> Y=5 -> Z=1.5, do(X=0) -> Y=0 -> Z=0
        assert abs(effect - 1.5) < 0.01

    def test_explain_why(self):
        """Test causal explanation."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.8
        ))
        model.add_causal_relation(CausalRelation(
            cause="Z", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.3
        ))

        explanation = model.explain_why("Y")
        assert "outcome" in explanation
        assert len(explanation["direct_causes"]) == 2

    def test_explain_why_no_causes(self):
        """Test explanation when no causes exist."""
        model = CausalModel("test")
        model.add_variable("Y")

        explanation = model.explain_why("Y")
        assert len(explanation["direct_causes"]) == 0


class TestCausalModelCounterfactual:
    """Counterfactual reasoning tests."""

    def test_abduce_infers_noise(self):
        """Test that abduction infers noise from observations."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        # If X=5, Y should be 10. If we observe Y=12, noise = 12 - 10 = 2
        model.add_variable("X", is_exogenous=True)

        exogenous = model._abduce({"X": 5, "Y": 12})
        assert exogenous["Y"] == 2.0  # 12 - (2.0 * 5)

    def test_predict_with_exogenous(self):
        """Test prediction with exogenous variables."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        model.add_variable("X", is_exogenous=True)

        result = model._predict_with_exogenous({"X": 3}, {"Y": 1.0})
        assert result["Y"] == 7.0  # 2.0 * 3 + 1.0

    def test_counterfactual_three_step(self):
        """Test full three-step counterfactual."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        model.add_variable("X", is_exogenous=True)

        # Factual: X=5, Y=12 (noise=2)
        # Counterfactual: If X had been 3, Y would have been 2*3+2=8
        cf = Counterfactual(
            factual_world={"X": 5, "Y": 12},
            intervention=Intervention("X", 3)
        )
        result = model.counterfactual(cf)
        assert result["Y"] == 8.0  # 2.0 * 3 + 2


class TestCounterfactualEndogenousIntervention:
    """Tests for counterfactual reasoning with endogenous variable intervention.

    Regression tests for bug: _predict_with_exogenous() was recomputing ALL
    endogenous variables, overwriting the intervened variable's value.
    """

    def test_predict_skip_vars_endogenous(self):
        """Test that _predict_with_exogenous preserves intervened endogenous variables."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        model.add_causal_relation(CausalRelation(
            cause="Y", effect="Z",
            relation_type=CausalRelationType.DIRECT,
            strength=0.3,
            mechanism=lambda c: 0.5 * c.get("Y", 0)
        ))
        # X is endogenous (not exogenous)

        # Without skip_vars, Y=99 should be overwritten by structural equation
        result_no_skip = model._predict_with_exogenous({"X": 5, "Y": 99, "Z": 0}, {"Z": 0})
        assert result_no_skip["Y"] == 10.0  # 2.0 * 5 = 10, NOT 99

        # With skip_vars, Y=99 should be preserved
        result_skip = model._predict_with_exogenous(
            {"X": 5, "Y": 99, "Z": 0}, {"Z": 0}, skip_vars={"Y"}
        )
        assert result_skip["Y"] == 99  # Preserved because Y is in skip_vars
        # Z should still be computed correctly using the preserved Y value
        assert result_skip["Z"] == 49.5  # 0.5 * 99 = 49.5

    def test_counterfactual_endogenous_intervention(self):
        """Test counterfactual with intervention on an endogenous variable."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        model.add_causal_relation(CausalRelation(
            cause="Y", effect="Z",
            relation_type=CausalRelationType.DIRECT,
            strength=0.3,
            mechanism=lambda c: 0.5 * c.get("Y", 0)
        ))

        # Factual: X=5, Y=12 (noise=12-10=2), Z=6 (noise=6-6=0)
        # Counterfactual: If Y had been 3 instead of 12
        # Y should be held at 3, Z should be 0.5*3+0 = 1.5
        cf = Counterfactual(
            factual_world={"X": 5, "Y": 12, "Z": 6},
            intervention=Intervention("Y", 3)
        )
        result = model.counterfactual(cf)

        # Y must equal the intervention value, NOT recomputed by structural equation
        assert result["Y"] == 3, f"Y should be intervention value 3, got {result['Y']}"
        # Z should be computed from intervened Y=3, with exogenous noise=0
        assert result["Z"] == 1.5, f"Z should be 0.5*3=1.5, got {result['Z']}"
        # X should remain unchanged (it's an ancestor of Y, not a descendant)
        assert result["X"] == 5

    def test_counterfactual_exogenous_intervention_still_works(self):
        """Test that counterfactual with exogenous intervention still works correctly."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))
        model.add_variable("X", is_exogenous=True)

        # Factual: X=5, Y=12 (noise=2)
        # Counterfactual: If X had been 3, Y would have been 2*3+2=8
        cf = Counterfactual(
            factual_world={"X": 5, "Y": 12},
            intervention=Intervention("X", 3)
        )
        result = model.counterfactual(cf)
        assert result["Y"] == 8.0  # 2.0 * 3 + 2


class TestCausalReasoner:
    """Tests for CausalReasoner."""

    def test_create_model(self):
        """Test model creation."""
        reasoner = CausalReasoner()
        model = reasoner.create_model("test")
        assert isinstance(model, CausalModel)
        assert model.name == "test"
        assert reasoner.active_model == "test"

    def test_get_model(self):
        """Test model retrieval."""
        reasoner = CausalReasoner()
        reasoner.create_model("model1")
        reasoner.create_model("model2")

        assert reasoner.get_model("model1") is not None
        assert reasoner.get_model("model1").name == "model1"

    def test_get_model_active(self):
        """Test getting active model."""
        reasoner = CausalReasoner()
        reasoner.create_model("active")
        model = reasoner.get_model()
        assert model is not None
        assert model.name == "active"

    def test_get_model_not_found(self):
        """Test getting non-existent model."""
        reasoner = CausalReasoner()
        assert reasoner.get_model("nonexistent") is None

    def test_answer_what_if(self):
        """Test intervention through reasoner."""
        reasoner = CausalReasoner()
        model = reasoner.create_model("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5,
            mechanism=lambda c: 2.0 * c.get("X", 0)
        ))

        result = reasoner.answer_what_if({"variable": "X", "value": 5})
        assert result["X"] == 5
        assert result["Y"] == 10.0

    def test_answer_why(self):
        """Test explanation through reasoner."""
        reasoner = CausalReasoner()
        model = reasoner.create_model("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT, strength=0.5
        ))

        result = reasoner.answer_why("Y")
        assert "direct_causes" in result

    def test_answer_what_if_no_model(self):
        """Test what_if without model."""
        reasoner = CausalReasoner()
        # Clear any existing models
        reasoner.models.clear()
        reasoner.active_model = None
        result = reasoner.answer_what_if({"variable": "X", "value": 5})
        assert "error" in result

    def test_answer_why_no_model(self):
        """Test why without model."""
        reasoner = CausalReasoner()
        reasoner.models.clear()
        reasoner.active_model = None
        result = reasoner.answer_why("Y")
        assert "error" in result

    def test_answer_counterfactual_no_model(self):
        """Test counterfactual without model."""
        reasoner = CausalReasoner()
        reasoner.models.clear()
        reasoner.active_model = None
        result = reasoner.answer_what_would_have(
            factual={"X": 5, "Y": 10},
            intervention={"variable": "X", "value": 3}
        )
        assert "error" in result


class TestGetCausalReasoner:
    """Test singleton pattern."""

    def test_get_causal_reasoner_returns_instance(self):
        """Test that get_causal_reasoner returns a CausalReasoner."""
        reasoner = get_causal_reasoner()
        assert isinstance(reasoner, CausalReasoner)

    def test_get_causal_reasoner_singleton(self):
        """Test that get_causal_reasoner returns same instance."""
        r1 = get_causal_reasoner()
        r2 = get_causal_reasoner()
        assert r1 is r2


class TestGraphConversion:
    """Test conversion between CausalGraph (discovery) and CausalModel (reasoning)."""

    def test_graph_to_model_basic(self):
        """Test basic conversion of directed edges."""
        graph = CausalGraph(
            nodes=["X", "Y"],
            edges=[CausalEdge("X", "Y", EdgeDirection.DIRECTED, strength=0.5)],
        )
        model = causal_graph_to_model(graph, "test")
        assert "X" in model.variables
        assert "Y" in model.variables
        assert ("X", "Y") in model.relations
        assert model.relations[("X", "Y")].strength == 0.5

    def test_graph_to_model_undirected_skipped(self):
        """Test that undirected edges are skipped during conversion."""
        graph = CausalGraph(
            nodes=["X", "Y"],
            edges=[CausalEdge("X", "Y", EdgeDirection.UNDIRECTED)],
        )
        model = causal_graph_to_model(graph, "test")
        assert len(model.relations) == 0

    def test_graph_to_model_intervention_works(self):
        """Test that interventions work on converted model."""
        graph = CausalGraph(
            nodes=["X", "Y", "Z"],
            edges=[
                CausalEdge("X", "Y", EdgeDirection.DIRECTED, strength=0.5),
                CausalEdge("Y", "Z", EdgeDirection.DIRECTED, strength=0.3),
            ],
        )
        model = causal_graph_to_model(graph, "test")
        result = model.intervene(
            Intervention("X", 10, context={"X": 10})
        )
        # X=10, Y=0.5*10=5, Z=0.3*5=1.5
        assert result["Y"] == 5.0
        assert result["Z"] == 1.5

    def test_graph_to_model_exogenous_detection(self):
        """Test that root nodes are detected as exogenous."""
        graph = CausalGraph(
            nodes=["X", "Y", "Z"],
            edges=[
                CausalEdge("X", "Y", EdgeDirection.DIRECTED),
                CausalEdge("Y", "Z", EdgeDirection.DIRECTED),
            ],
        )
        model = causal_graph_to_model(graph, "test")
        assert "X" in model.exogenous
        assert "Y" not in model.exogenous
        assert "Z" not in model.exogenous

    def test_graph_to_model_invalid_type(self):
        """Test that invalid type raises TypeError."""
        with pytest.raises(TypeError, match="Expected CausalGraph"):
            causal_graph_to_model("not a graph")

    def test_model_to_graph(self):
        """Test conversion from CausalModel to CausalGraph."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="X", effect="Y",
            relation_type=CausalRelationType.DIRECT,
            strength=0.5,
            confidence=0.9,
            evidence=["test"],
        ))
        graph = model_to_causal_graph(model)
        assert len(graph.nodes) == 2
        assert len(graph.edges) == 1
        assert graph.has_edge("X", "Y")

    def test_roundtrip_conversion(self):
        """Test that model -> graph -> model preserves structure."""
        model = CausalModel("test")
        model.add_causal_relation(CausalRelation(
            cause="A", effect="B",
            relation_type=CausalRelationType.DIRECT,
            strength=0.7,
        ))
        model.add_causal_relation(CausalRelation(
            cause="B", effect="C",
            relation_type=CausalRelationType.DIRECT,
            strength=0.4,
        ))

        graph = model_to_causal_graph(model)
        model2 = causal_graph_to_model(graph, "roundtrip")

        # Structure should be preserved
        assert "A" in model2.variables
        assert "B" in model2.variables
        assert "C" in model2.variables
        assert ("A", "B") in model2.relations
        assert ("B", "C") in model2.relations
