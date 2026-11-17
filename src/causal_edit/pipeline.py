"""Shared plumbing for the scripts: data streams, cached models, evaluation sets."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from causal_edit import ROOT
from causal_edit.scenarios import (
    Scenario,
    design_matrix,
    get_scenario,
    make_rng,
    population_truth,
    sample_covariates,
    simulate,
    true_effect,
)
from causal_edit.target import Params, load_params, save_params, train_target

MODELS = ROOT / "results" / "models"


def outcome_key(scenario: Scenario) -> str:
    """S2 and S3 share the outcome model, hence the same trial data and the same B4."""
    return f"effect{scenario.base_effect:g}+{scenario.het_effect:g}x3"


def training_data(scenario: Scenario, seed: int, design: str, n: int) -> dict:
    """First n patients of the seed's training stream (smaller n are nested subsets)."""
    label = (
        f"{scenario.name}-obs-train"
        if design == "observational"
        else f"{outcome_key(scenario)}-trial"
    )
    largest = simulate(scenario, 100_000, make_rng(seed, label), design)
    return {key: value[:n] for key, value in largest.items()}


def extra_data(scenario: Scenario, seed: int, design: str, n: int) -> dict:
    """Fresh patients for fine-tuning (B2: observational, B8: trial); nested in n."""
    full = simulate(scenario, 10_000, make_rng(seed, f"{scenario.name}-{design}-extra"), design)
    return {key: value[:n] for key, value in full.items()}


def covariate_sample(seed: int, m: int) -> np.ndarray:
    """The unlabeled x sample (no t, no y) available to B3, B7 and the evaluate tool."""
    return sample_covariates(m, make_rng(seed, "covariate-sample"))


def trained_model(
    config: dict, scenario: Scenario, target: str, design: str, n: int, seed: int
) -> Params:
    """Train (or load from results/models/) one target on n patients."""
    prefix = scenario.name if design == "observational" else outcome_key(scenario)
    path = MODELS / f"{prefix}_{target}_{design}_{n}_seed{seed}.json"
    if path.exists():
        return load_params(path)
    data = training_data(scenario, seed, design, n)
    params = train_target(
        design_matrix(data["x"], data["t"]),
        data["y"],
        config["targets"][target],
        seed,
        config["training"]["max_iter"],
    )
    save_params(params, path)
    return params


def evaluation_sets(config: dict, name: str) -> dict:
    """Fresh patients shared by all seeds: x and tau for regret, labeled sets for fit."""
    scenario = get_scenario(name, config)
    data, seed = config["data"], config["data"]["eval_seed"]
    x = sample_covariates(data["n_eval"], make_rng(seed, "eval-x"))
    return {
        "scenario": scenario,
        "x": x,
        "tau": true_effect(scenario, x),
        "trial": simulate(scenario, data["n_fit"], make_rng(seed, f"{name}-fit-trial"), "trial"),
        "obs": simulate(
            scenario, data["n_fit"], make_rng(seed, f"{name}-fit-obs"), "observational"
        ),
        "truth": population_truth(scenario, data["n_population"], seed),
    }


def results_dir() -> Path:
    path = ROOT / "results"
    path.mkdir(exist_ok=True)
    return path
