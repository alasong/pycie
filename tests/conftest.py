"""Shared fixtures for PyCIE tests."""

import pytest
import numpy as np
import pandas as pd
from pycie.causal_discovery.types import (
    CausalGraph, CausalEdge, EdgeDirection
)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def chain_graph():
    """X -> M -> Y"""
    return CausalGraph(
        nodes=['X', 'M', 'Y'],
        edges=[
            CausalEdge(source='X', target='M', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='M', target='Y', direction=EdgeDirection.DIRECTED),
        ]
    )


@pytest.fixture
def confounded_graph():
    """Z -> X -> Y, Z -> Y"""
    return CausalGraph(
        nodes=['X', 'Y', 'Z'],
        edges=[
            CausalEdge(source='Z', target='X', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='X', target='Y', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Z', target='Y', direction=EdgeDirection.DIRECTED),
        ]
    )


@pytest.fixture
def collider_graph():
    """X -> M <- Y"""
    return CausalGraph(
        nodes=['X', 'M', 'Y'],
        edges=[
            CausalEdge(source='X', target='M', direction=EdgeDirection.DIRECTED),
            CausalEdge(source='Y', target='M', direction=EdgeDirection.DIRECTED),
        ]
    )


@pytest.fixture
def chain_data(rng):
    """X -> Y -> Z"""
    n = 300
    X = rng.standard_normal(n)
    Y = 0.8 * X + 0.2 * rng.standard_normal(n)
    Z = 0.8 * Y + 0.2 * rng.standard_normal(n)
    return pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})


@pytest.fixture
def confounded_data(rng):
    """Z -> X -> Y, Z -> Y"""
    n = 500
    Z = rng.standard_normal(n)
    X = 0.6 * Z + 0.4 * rng.standard_normal(n)
    Y = 0.5 * X + 0.4 * Z + 0.3 * rng.standard_normal(n)
    return pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})


@pytest.fixture
def scm_with_equations():
    """CausalModel with structural equations for intervention/counterfactual tests."""
    from pycie.causal_reasoning import (
        CausalModel, CausalRelation, CausalRelationType
    )
    model = CausalModel("test_scm")
    model.add_causal_relation(CausalRelation(
        cause="X", effect="Y",
        relation_type=CausalRelationType.DIRECT,
        strength=0.5,
        mechanism=lambda causes: 0.5 * causes.get("X", 0)
    ))
    model.add_causal_relation(CausalRelation(
        cause="Y", effect="Z",
        relation_type=CausalRelationType.DIRECT,
        strength=0.3,
        mechanism=lambda causes: 0.3 * causes.get("Y", 0)
    ))
    return model
