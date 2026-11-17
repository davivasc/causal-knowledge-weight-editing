import numpy as np

from causal_edit.baselines import (
    b3_optimize,
    b5_random_edit,
    b6_sign_flip,
    b7_output_shift,
    k1,
    k2,
    k3,
)
from causal_edit.metrics import edit_size, implied_effect
from causal_edit.scenarios import design_matrix, make_rng
from causal_edit.target import forward


def test_b3_hits_the_stated_average_effect(params, obs_data):
    x = obs_data["x"][:1000]
    edited, info = b3_optimize(params, x, k2(0.09), penalty=1e-4)
    assert abs(implied_effect(edited, x).mean() - 0.09) < 0.01
    assert info["target_error"] < 0.01
    size = edit_size(params, edited)
    assert size["n_changed"] <= 16 and size["params_touched"] == "W1"
    # Only the treatment row of W1 moved.
    np.testing.assert_array_equal(edited["W1"][:3], params["W1"][:3])


def test_b3_subgroup_knowledge_within_reach(params, obs_data):
    x = obs_data["x"][:1000]
    high = x[:, 2] > 0
    before = implied_effect(params, x)
    targets = (before[high].mean() + 0.15, before[~high].mean() + 0.20)
    edited, info = b3_optimize(params, x, k3(*targets), penalty=1e-4)
    tau = implied_effect(edited, x)
    assert abs(tau[high].mean() - targets[0]) < 0.01
    assert abs(tau[~high].mean() - targets[1]) < 0.01
    assert info["target_error"] < 0.01


def test_treatment_column_edit_cannot_pass_the_untreated_ceiling(params, obs_data):
    # The edit moves f(x, 1) only, so the implied effect is capped by 1 - f(x, 0). In the
    # confounded model f(x, 0) is too high, which puts large subgroup effects out of reach.
    x = obs_data["x"][:1000]
    high = x[:, 2] > 0
    untreated = forward(params, design_matrix(x, 0.0))
    edited, info = b3_optimize(params, x, k3(0.60, -0.10), penalty=1e-4)
    np.testing.assert_array_equal(forward(edited, design_matrix(x, 0.0)), untreated)
    assert implied_effect(edited, x)[high].mean() < 1 - untreated[high].mean()
    assert info["target_error"] > 0.05


def test_b3_qualitative_knowledge_stops_at_zero(params, obs_data):
    x = obs_data["x"][:1000]
    assert implied_effect(params, x).mean() < -0.1
    edited, _ = b3_optimize(params, x, k1(), penalty=1e-3)
    assert -0.02 < implied_effect(edited, x).mean() < 0.02


def test_b5_matches_norm_and_support(params):
    reference = b6_sign_flip(params)
    random_edit = b5_random_edit(params, reference, make_rng(0, "b5"))
    assert np.isclose(edit_size(params, random_edit)["l2"], edit_size(params, reference)["l2"])
    assert edit_size(params, random_edit)["params_touched"] == "W1"
    np.testing.assert_array_equal(random_edit["W2"], params["W2"])


def test_b6_flips_only_the_treatment_row(params):
    flipped = b6_sign_flip(params)
    np.testing.assert_array_equal(flipped["W1"][3], -params["W1"][3])
    np.testing.assert_array_equal(flipped["W1"][:3], params["W1"][:3])


def test_b7_shift_reproduces_the_stated_effect():
    rng = np.random.default_rng(0)
    x_sample, x_eval = rng.normal(size=(1000, 3)), rng.normal(size=(500, 3))
    tau_sample, tau_eval = rng.normal(-0.3, 0.1, 1000), rng.normal(-0.3, 0.1, 500)
    shifted = b7_output_shift(tau_eval, x_eval, tau_sample, x_sample, k2(0.09))
    np.testing.assert_allclose(shifted - tau_eval, 0.09 - tau_sample.mean())
    by_group = b7_output_shift(tau_sample, x_sample, tau_sample, x_sample, k3(0.3, -0.1))
    assert np.isclose(by_group[x_sample[:, 2] > 0].mean(), 0.3)
    assert np.isclose(by_group[x_sample[:, 2] <= 0].mean(), -0.1)
