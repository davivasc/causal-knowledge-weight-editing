import numpy as np

from causal_edit.scenarios import (
    get_scenario,
    make_rng,
    population_truth,
    simulate,
    true_effect,
    true_effect_mc,
    true_effect_quadrature,
)

POINTS = np.array([[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [-0.5, 2.0, -1.5], [0.3, 0.1, -0.33]])


def test_true_effect_matches_numerical_integration(config):
    for name in ("S1", "S2", "S3"):
        scenario = get_scenario(name, config)
        reference = np.array([true_effect_quadrature(scenario, row) for row in POINTS])
        np.testing.assert_allclose(true_effect(scenario, POINTS), reference, atol=1e-8)


def test_large_monte_carlo_matches_numerical_integration(s2):
    reference = np.array([true_effect_quadrature(s2, row) for row in POINTS])
    estimate = true_effect_mc(s2, POINTS, make_rng(0, "mc"), draws=400_000)
    np.testing.assert_allclose(estimate, reference, atol=4e-3)


def test_s2_effect_changes_sign_at_minus_one_third(s2):
    x = np.array([[0.2, 0.4, -0.34], [0.2, 0.4, -0.32]])
    tau = true_effect(s2, x)
    assert tau[0] < 0 < tau[1]


def test_s1_treatment_helps_everyone(config):
    s1 = get_scenario("S1", config)
    x = make_rng(1, "x").standard_normal((5000, 3))
    assert (true_effect(s1, x) > 0).all()


def test_same_seed_same_data(s2):
    a = simulate(s2, 500, make_rng(3, "obs"), "observational")
    b = simulate(s2, 500, make_rng(3, "obs"), "observational")
    c = simulate(s2, 500, make_rng(4, "obs"), "observational")
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert not np.array_equal(a["x"], c["x"])


def test_observational_treatment_follows_severity_and_trial_does_not(s2):
    obs = simulate(s2, 20_000, make_rng(0, "o"), "observational")
    trial = simulate(s2, 20_000, make_rng(0, "t"), "trial")
    assert np.corrcoef(obs["s"], obs["t"])[0, 1] > 0.5
    assert abs(np.corrcoef(trial["s"], trial["t"])[0, 1]) < 0.03
    assert abs(trial["t"].mean() - 0.5) < 0.02


def test_s3_confounding_grows_with_x3(config):
    s3 = get_scenario("S3", config)
    obs = simulate(s3, 60_000, make_rng(0, "s3"), "observational")
    high, low = obs["x"][:, 2] > 1, obs["x"][:, 2] < -1
    corr_high = np.corrcoef(obs["s"][high], obs["t"][high])[0, 1]
    corr_low = np.corrcoef(obs["s"][low], obs["t"][low])[0, 1]
    assert corr_high > corr_low + 0.2


def test_population_truth_is_reproducible(s2):
    assert population_truth(s2, 20_000, 7) == population_truth(s2, 20_000, 7)
