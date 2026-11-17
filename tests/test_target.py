import numpy as np
import pytest

from causal_edit.metrics import implied_effect
from causal_edit.scenarios import design_matrix, make_rng, simulate
from causal_edit.target import (
    copy_params,
    finetune,
    fit_sklearn_mlp,
    forward,
    from_json,
    from_sklearn_mlp,
    loss_and_gradient,
    n_params,
    round_params,
    to_json,
    train_target,
)


def test_numpy_forward_reproduces_sklearn(sk_model, params, obs_data):
    X = design_matrix(obs_data["x"], obs_data["t"])
    restored = from_json(to_json(params))
    np.testing.assert_allclose(forward(restored, X), sk_model.predict_proba(X)[:, 1], atol=1e-9)


def test_two_hidden_layers_forward_reproduces_sklearn(obs_data):
    X = design_matrix(obs_data["x"], obs_data["t"])
    model = fit_sklearn_mlp(X, obs_data["y"], (16, 16), seed=1, max_iter=20)
    weights = from_sklearn_mlp(model)
    np.testing.assert_allclose(forward(weights, X), model.predict_proba(X)[:, 1], atol=1e-9)


def test_export_import_is_identity(params):
    restored = from_json(to_json(params))
    assert list(restored) == list(params)
    for name in params:
        np.testing.assert_array_equal(restored[name], params[name])


def test_parameter_counts(config, obs_data):
    X = design_matrix(obs_data["x"], obs_data["t"])[:300]
    y = obs_data["y"][:300]
    expected = {"logistic": 6, "mlp16": 97, "mlp16x16": 369, "mlp32x32": 1249, "mlp64x64": 4545}
    for name, spec in config["targets"].items():
        assert n_params(train_target(X, y, spec, seed=0, max_iter=2)) == expected[name]


def test_rounding_to_four_decimals_barely_moves_the_ate(params, obs_data):
    x = obs_data["x"][:1000]
    before = implied_effect(params, x).mean()
    after = implied_effect(round_params(params, 4), x).mean()
    assert abs(before - after) < 0.005


def test_same_seed_same_network(obs_data):
    X = design_matrix(obs_data["x"], obs_data["t"])[:1000]
    y = obs_data["y"][:1000]
    a = from_sklearn_mlp(fit_sklearn_mlp(X, y, (16,), seed=5, max_iter=15))
    b = from_sklearn_mlp(fit_sklearn_mlp(X, y, (16,), seed=5, max_iter=15))
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize("target", ["logistic", "mlp16", "mlp16x16"])
def test_gradient_matches_finite_differences(config, obs_data, target):
    X = design_matrix(obs_data["x"], obs_data["t"])[:200]
    y = obs_data["y"][:200]
    weights = train_target(X, y, config["targets"][target], seed=0, max_iter=5)
    _, grads = loss_and_gradient(weights, X, y)
    rng = np.random.default_rng(0)
    for name in weights:
        index = tuple(int(rng.integers(size)) for size in weights[name].shape)
        up, down = copy_params(weights), copy_params(weights)
        up[name][index] += 1e-6
        down[name][index] -= 1e-6
        numeric = (loss_and_gradient(up, X, y)[0] - loss_and_gradient(down, X, y)[0]) / 2e-6
        assert abs(numeric - grads[name][index]) < 1e-6


def test_finetune_on_trial_data_moves_the_effect_up(params, s2):
    trial = simulate(s2, 2000, make_rng(0, "ft"), "trial")
    tuned = finetune(
        params, design_matrix(trial["x"], trial["t"]), trial["y"], make_rng(0, "ft-rng")
    )
    x = trial["x"]
    assert implied_effect(tuned, x).mean() > implied_effect(params, x).mean() + 0.1
