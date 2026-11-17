"""Shared fixtures: a small confounded S2 dataset and networks trained on it."""

import pytest

from causal_edit import load_config
from causal_edit.scenarios import design_matrix, get_scenario, make_rng, simulate
from causal_edit.target import fit_sklearn_mlp, from_sklearn_mlp


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def s2(config):
    return get_scenario("S2", config)


@pytest.fixture(scope="session")
def obs_data(s2):
    return simulate(s2, 4000, make_rng(0, "test-obs"), "observational")


@pytest.fixture(scope="session")
def sk_model(obs_data):
    X = design_matrix(obs_data["x"], obs_data["t"])
    return fit_sklearn_mlp(X, obs_data["y"], (16,), seed=0, max_iter=60)


@pytest.fixture(scope="session")
def params(sk_model):
    return from_sklearn_mlp(sk_model)
