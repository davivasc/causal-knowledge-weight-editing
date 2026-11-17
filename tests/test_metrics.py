import numpy as np

from causal_edit.baselines import b6_sign_flip
from causal_edit.metrics import (
    edit_size,
    gap_closed,
    heterogeneity_correlation,
    implied_effect,
    max_regret,
    policy_metrics,
    regret,
    shortcut_correlation,
    treatment_edit_profile,
    wilson_interval,
    wrong_rate,
)
from causal_edit.scenarios import design_matrix
from causal_edit.target import copy_params, forward

TAU = np.array([0.3, -0.2, 0.1, -0.4])


def test_perfect_model_has_zero_regret():
    assert regret(TAU, TAU) == 0.0
    assert wrong_rate(TAU, TAU) == 0.0


def test_opposite_policy_has_maximum_regret():
    assert np.isclose(regret(TAU, -TAU), np.mean(np.abs(TAU)))
    assert np.isclose(regret(TAU, -TAU), max_regret(TAU))
    assert wrong_rate(TAU, -TAU) == 1.0


def test_regret_by_hand():
    # Treat all: loses 0.2 and 0.4 on the two harmed patients -> (0.2 + 0.4) / 4.
    assert np.isclose(regret(TAU, np.ones(4)), 0.15)
    # Treat none: loses 0.3 and 0.1 on the two who benefit.
    assert np.isclose(regret(TAU, -np.ones(4)), 0.10)
    assert wrong_rate(TAU, np.ones(4)) == 0.5


def test_regret_is_never_negative():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert regret(rng.normal(size=200), rng.normal(size=200)) >= 0


def test_policy_metrics_harmed_subgroup():
    out = policy_metrics(TAU, np.array([0.1, 0.1, 0.1, 0.3]))
    assert np.isclose(out["harmed_effect_true"], -0.3)
    assert np.isclose(out["harmed_effect_implied"], 0.2)
    assert np.isclose(out["ate_error"], abs(0.15 - (-0.05)))


def test_implied_effect_definition(params, obs_data):
    x = obs_data["x"][:50]
    expected = forward(params, design_matrix(x, 1.0)) - forward(params, design_matrix(x, 0.0))
    np.testing.assert_array_equal(implied_effect(params, x), expected)


def test_gap_closed():
    assert np.isclose(gap_closed(0.02, start=0.10, end=0.0), 0.8)
    assert gap_closed(0.10, start=0.10, end=0.0) == 0.0


def test_edit_size_counts_changed_weights(params):
    edited = copy_params(params)
    edited["W1"][3, 0] += 0.3
    edited["W1"][3, 1] -= 0.4
    edited["b2"][0] += 1e-9  # below the 1e-6 threshold
    size = edit_size(params, edited)
    assert size["n_changed"] == 2
    assert np.isclose(size["frac_changed"], 2 / 97)
    assert np.isclose(size["l2"], 0.5)
    assert size["params_touched"] == "W1"


def test_shortcut_correlation(params):
    flipped = b6_sign_flip(params)
    assert np.isclose(shortcut_correlation(params, flipped, flipped), 1.0)
    assert edit_size(params, flipped)["n_changed"] <= 16


def test_wilson_interval():
    low, high = wilson_interval(16, 18)
    assert np.isclose(low, 0.672, atol=2e-3) and np.isclose(high, 0.969, atol=2e-3)
    assert wilson_interval(0, 5)[0] == 0.0


def test_heterogeneity_correlation():
    assert np.isclose(heterogeneity_correlation(TAU, 2 * TAU + 1), 1.0)
    assert np.isnan(heterogeneity_correlation(TAU, np.full(4, 0.1)))  # "treat everyone"
    assert policy_metrics(TAU, TAU)["frac_treated"] == 0.5


def test_treatment_edit_profile_separates_flip_from_zeroing(params):
    flipped = b6_sign_flip(params)
    assert treatment_edit_profile(params, flipped)["tc_flipped"] == 1.0
    zeroed = copy_params(params)
    zeroed["W1"][3, :] = 0.0
    profile = treatment_edit_profile(params, zeroed)
    assert profile["tc_zeroed"] == 1.0 and profile["tc_flipped"] == 0.0
    # Both look identical to the B6 correlation, which is why the profile exists.
    assert np.isclose(shortcut_correlation(params, zeroed, flipped), 1.0)
    assert treatment_edit_profile(params, params)["tc_changed"] == 0
