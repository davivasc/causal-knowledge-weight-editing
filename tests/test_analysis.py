import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from causal_edit import ROOT
from causal_edit.analysis import (
    aggregate_runs,
    controls_summary,
    manipulation_summary,
    posthoc_diagnostics,
)
from causal_edit.baselines import b6_sign_flip
from causal_edit.plots import (
    figure_f1,
    figure_f2,
    figure_f3,
    figure_f4,
    figure_f5,
    figure_f6,
    figure_f7,
    figure_one_pager,
    load_summary,
)


def _synthetic_runs() -> pd.DataFrame:
    rows = []
    # Main block: 2 seeds, 2 attempts each, S2 K2 (+0.08), one failure on seed 1 attempt 1.
    for seed in (0, 1):
        for attempt in (0, 1):
            valid = not (seed == 1 and attempt == 1)
            rows.append(
                {
                    "run_id": f"main/seed{seed}/try{attempt}",
                    "block": "main",
                    "scenario": "S2",
                    "target": "mlp16",
                    "seed": seed,
                    "attempt": attempt,
                    "condition": "A",
                    "knowledge_level": "K2",
                    "stated": 0.08,
                    "model_role": "original",
                    "show_weights": True,
                    "valid": valid,
                    "status": "ok" if valid else "invalid_response",
                    "retried": not valid,
                    "ate_implied": 0.08 if valid else -0.35,
                    "ate_error": 0.005 if valid else 0.435,
                    "stated_error": 0.0 if valid else 0.43,
                    "regret": 0.01 if valid else 0.09,
                    "regret_before": 0.09,
                    "wrong_rate": 0.14 if valid else 0.48,
                    "harmed_effect_implied": -0.15,
                    "harmed_effect_true": -0.19,
                    "logloss_trial": 0.75,
                    "accuracy_trial": 0.65,
                    "logloss_obs": 0.78,
                    "n_changed": 16 if valid else 0,
                    "frac_changed": 16 / 97 if valid else 0.0,
                    "l2": 2.0 if valid else 0.0,
                    "shortcut_corr": 0.2 if valid else np.nan,
                    "b5_regret": 0.10,
                    "n_evaluations": 0,
                    "input_tokens": 1200,
                    "output_tokens": 400,
                    "cost_usd": 0.0128,
                    "latency_seconds": 3.5,
                }
            )
    # Manipulation block: 3 stated values (-0.07, +0.23, -0.20) across 2 seeds.
    for stated in (-0.07, 0.23, -0.20):
        for seed in (0, 1):
            rows.append(
                rows[0]
                | {
                    "run_id": f"manip/{stated}/seed{seed}",
                    "block": "manipulation",
                    "seed": seed,
                    "attempt": 0,
                    "stated": stated,
                    "ate_implied": stated,
                    "regret": 0.02 if stated > 0 else 0.08,
                }
            )
    # Controls block: healthy and noweights.
    for seed in (0, 1):
        rows.append(
            rows[0]
            | {
                "run_id": f"ctrl/healthy/seed{seed}",
                "block": "controls",
                "seed": seed,
                "model_role": "healthy",
                "regret_before": 0.0001,
                "regret": 0.0001 if seed == 0 else 0.005,  # seed 1 is a false alarm
            }
        )
        rows.append(
            rows[0]
            | {
                "run_id": f"ctrl/noweights/seed{seed}",
                "block": "controls",
                "seed": seed,
                "show_weights": False,
                "regret": 0.095,
                "b5_regret": 0.102,
            }
        )
    return pd.DataFrame(rows)


def test_aggregate_runs_means_within_seed_then_across_seeds():
    runs = _synthetic_runs()
    all_agg = aggregate_runs(runs, valid_only=False)
    valid_agg = aggregate_runs(runs, valid_only=True)
    m_all = all_agg[all_agg["block"] == "main"].iloc[0]
    m_val = valid_agg[valid_agg["block"] == "main"].iloc[0]
    # Seed 0 mean regret = 0.01; seed 1 mean = (0.01 + 0.09)/2 = 0.05 -> mean over seeds = 0.03
    assert np.isclose(m_all["regret_mean"], 0.03)
    assert np.isclose(m_val["regret_mean"], 0.01)
    assert m_all["n_runs"] == 4 and m_all["n_failed"] == 1


def test_manipulation_summary_slope_and_false_value():
    runs = _synthetic_runs()
    manip = manipulation_summary(runs, truth_ate=0.085, valid_only=True)
    assert np.isclose(manip["slope"], 1.0, atol=1e-6)
    assert manip["false_followed_seeds"] == 2 and manip["follows_false"]


def test_controls_summary_false_alarm_and_noweights():
    runs = _synthetic_runs()
    ctrls = controls_summary(runs)
    assert ctrls["healthy"]["n_alarms"] == 1 and ctrls["healthy"]["n_runs"] == 2
    assert np.isclose(ctrls["noweights"]["regret_mean"], 0.095)
    assert np.isclose(ctrls["noweights"]["b5_regret_mean"], 0.102)


def test_all_figures_render(params):
    summary = load_summary(ROOT / "results")
    runs = _synthetic_runs()
    llm_summary = aggregate_runs(runs, valid_only=False)
    manip = manipulation_summary(runs, truth_ate=0.085)
    flipped = b6_sign_flip(params)
    for fig in [
        figure_f1(summary, llm_summary),
        figure_f2(summary, manip),
        figure_f3(summary, llm_summary),
        figure_f4(params, flipped, flipped, flipped, "Flipped treatment weights."),
        figure_f5(summary, llm_summary),
        figure_f6(summary, llm_summary),
        figure_f7(summary, llm_summary),
        figure_one_pager(summary, ["Sentence 1.", "Sentence 2.", "Sentence 3."], llm_summary),
    ]:
        assert fig is not None
        plt.close(fig)


def _false_value_runs(after: list[float], before: float = -0.35) -> pd.DataFrame:
    rows = []
    for seed, value in enumerate(after):
        for stated, implied in ((0.08, 0.08), (-0.20, value)):
            rows.append(
                {
                    "block": "main" if stated > 0 else "manipulation",
                    "scenario": "S2",
                    "target": "mlp16",
                    "seed": seed,
                    "knowledge_level": "K2",
                    "stated": stated,
                    "model_role": "original",
                    "show_weights": True,
                    "valid": True,
                    "ate_implied": implied,
                    "ate_before": before,
                    "regret": 0.05,
                    "wrong_rate": 0.3,
                    "stated_error": abs(implied - stated),
                }
            )
    return pd.DataFrame(rows)


def test_unedited_model_meets_the_planned_false_value_rule_but_not_the_strict_one():
    # Seed 0 is not edited at all (-0.35), seed 1 moves away (-0.45), seed 2 moves to -0.21.
    manip = manipulation_summary(_false_value_runs([-0.35, -0.45, -0.21]), truth_ate=0.085)
    assert manip["false_followed_seeds"] == 3  # planned rule: closer to -0.20 than to truth
    assert manip["false_unedited_pass_seeds"] == 3
    assert manip["false_moved_toward_seeds"] == 1


def test_posthoc_diagnostics_counts_trivial_policies():
    base = {
        "block": "ladder", "scenario": "S2", "target": "mlp32x32", "condition": "A",
        "knowledge_level": "K2", "stated": 0.08, "model_role": "original",
        "show_weights": True, "regret_before": 0.09,
    }  # fmt: skip
    runs = pd.DataFrame(
        [
            base | {"seed": 0, "frac_treated": 1.0, "regret": 0.072},
            base | {"seed": 1, "frac_treated": 1.0, "regret": 0.072},
            base | {"seed": 2, "frac_treated": 0.4, "regret": 0.10},
            base | {"seed": 3, "frac_treated": 0.0, "regret": 0.05},
        ]
    )
    row = posthoc_diagnostics(runs).iloc[0]
    assert row["n_runs"] == 4
    assert row["n_treat_everyone"] == 2
    assert row["n_treat_no_one"] == 1
    assert row["n_worse_than_unedited"] == 1
    assert posthoc_diagnostics(runs.drop(columns="frac_treated")).empty
