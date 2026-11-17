"""All baselines that need no LLM: no network, no cost.

Writes to results/:
    truth.json                  population facts per scenario (the "published" numbers)
    baseline_runs.csv           one row per (scenario, target, seed, method, knowledge, n)
    baseline_summary.csv        mean and sd across seeds
    b3_penalty.csv              B3 on the whole penalty grid (the choice rule is applied to it)
    bias_by_quintile.csv        tau_f - tau of the original model by quintile of x3
    models/                     every trained target, full precision
"""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from causal_edit import load_config  # noqa: E402
from causal_edit.baselines import (  # noqa: E402
    Knowledge,
    b3_optimize,
    b5_random_edit,
    b6_sign_flip,
    b7_output_shift,
    finetune_on,
    k1,
    k2,
    k3,
)
from causal_edit.metrics import (  # noqa: E402
    accuracy,
    edit_size,
    implied_effect,
    log_loss,
    policy_metrics,
    shortcut_correlation,
    treatment_edit_profile,
)
from causal_edit.pipeline import (  # noqa: E402
    covariate_sample,
    evaluation_sets,
    extra_data,
    results_dir,
    trained_model,
)
from causal_edit.scenarios import design_matrix, make_rng, true_effect_mc  # noqa: E402
from causal_edit.target import forward  # noqa: E402

N_MAIN = 100_000


def knowledge_levels(truth: dict) -> dict[str, Knowledge]:
    """K2 and K3 state the true effects rounded to two decimals, as the prompt will."""
    return {
        "K1": k1(),
        "K2": k2(round(truth["ate"], 2)),
        "K3": k3(round(truth["effect_x3_pos"], 2), round(truth["effect_x3_nonpos"], 2)),
    }


def model_row(ev: dict, params, original=None, shortcut=None) -> dict:
    """Policy, fit and edit-size metrics of one set of weights."""
    row = policy_metrics(ev["tau"], implied_effect(params, ev["x"]))
    trial, obs = ev["trial"], ev["obs"]
    row["logloss_trial"] = log_loss(params, trial["x"], trial["t"], trial["y"])
    row["accuracy_trial"] = accuracy(params, trial["x"], trial["t"], trial["y"])
    row["logloss_obs"] = log_loss(params, obs["x"], obs["t"], obs["y"])
    # Arm-level predictions: the stated knowledge constrains their difference, not their level.
    row["mean_f0"] = float(forward(params, design_matrix(ev["x"], 0.0)).mean())
    row["mean_f1"] = float(forward(params, design_matrix(ev["x"], 1.0)).mean())
    if original is not None:
        size = edit_size(original, params)
        row.update(
            {key: size[key] for key in ("n_changed", "frac_changed", "l2", "params_touched")}
        )
        row.update(treatment_edit_profile(original, params))
        if shortcut is not None:
            row["shortcut_corr"] = shortcut_correlation(original, params, shortcut)
    return row


def run_seed(config: dict, seed: int, evals: dict, penalty: float | None) -> dict:
    grid = config["b3"]["penalty_grid"]
    rows, grid_rows, bias_rows = [], [], []
    x_sample = covariate_sample(seed, config["data"]["m_covariates"])

    def add(scenario, target, method, knowledge="", n=np.nan, **metrics):
        rows.append(
            {
                "scenario": scenario,
                "target": target,
                "seed": seed,
                "method": method,
                "knowledge": knowledge,
                "n": n,
                **metrics,
            }
        )

    def edits(name, target, ev, original, levels, full: bool):
        """B3, B5, B6, B7 and the reference policies for one original model."""
        tau_eval = implied_effect(original, ev["x"])
        tau_sample = implied_effect(original, x_sample)
        flipped = b6_sign_flip(original)
        add(name, target, "B0", n=N_MAIN, **model_row(ev, original))
        add(name, target, "treat_all", **policy_metrics(ev["tau"], np.ones(len(ev["tau"]))))
        add(name, target, "B6", **model_row(ev, flipped, original, flipped))
        for level in levels:
            knowledge = knowledge_levels(ev["truth"])[level]
            if level != "K1":
                shifted = b7_output_shift(tau_eval, ev["x"], tau_sample, x_sample, knowledge)
                add(name, target, "B7", level, **policy_metrics(ev["tau"], shifted))
            for value in grid if full else [penalty]:
                if value is None:
                    continue
                edited, info = b3_optimize(original, x_sample, knowledge, value)
                row = model_row(ev, edited, original, flipped) | info
                if full:
                    grid_rows.append(
                        {
                            "scenario": name,
                            "seed": seed,
                            "knowledge": level,
                            "penalty": value,
                            **row,
                        }
                    )
                if value == penalty:
                    add(name, target, "B3", level, **row)
                    if level == "K2" and full:
                        # B5: random edits matched to a reference edit. Until the LLM runs,
                        # the reference is the B3 edit (same entries, same L2 norm).
                        draws = [
                            model_row(
                                ev,
                                b5_random_edit(original, edited, make_rng(seed, f"b5-{name}-{d}")),
                                original,
                                flipped,
                            )
                            for d in range(config["b5"]["draws"])
                        ]
                        mean = pd.DataFrame(draws).mean(numeric_only=True).to_dict()
                        add(name, target, "B5", "K2", **mean)

    for name, ev in evals.items():
        scenario = ev["scenario"]
        main = config["main_target"]
        # B1: more observational data. The n = 100,000 model is B0, the one that gets edited.
        for n in config["data"]["n_obs"]:
            model = trained_model(config, scenario, main, "observational", n, seed)
            add(name, main, "B1", n=n, **model_row(ev, model))
        original = trained_model(config, scenario, main, "observational", N_MAIN, seed)
        edits(name, main, ev, original, ["K1", "K2", "K3"], full=True)

        ceiling = trained_model(config, scenario, main, "trial", config["data"]["n_trial"], seed)
        add(name, main, "B4", n=config["data"]["n_trial"], **model_row(ev, ceiling))

        n_extra = config["data"]["n_finetune_obs"]
        tuned = finetune_on(
            original,
            extra_data(scenario, seed, "observational", n_extra),
            make_rng(seed, f"b2-{name}"),
            config["finetune"],
        )
        add(name, main, "B2", n=n_extra, **model_row(ev, tuned, original))
        for n in config["data"]["n_finetune_trial"]:
            tuned = finetune_on(
                original,
                extra_data(scenario, seed, "trial", n),
                make_rng(seed, f"b8-{name}-{n}"),
                config["finetune"],
            )
            add(name, main, "B8", n=n, **model_row(ev, tuned, original))

        # Bias of the original model by quintile of x3.
        bias = implied_effect(original, ev["x"]) - ev["tau"]
        cuts = np.quantile(ev["x"][:, 2], [0.2, 0.4, 0.6, 0.8])
        group = np.digitize(ev["x"][:, 2], cuts)
        for quintile in range(5):
            bias_rows.append(
                {
                    "scenario": name,
                    "seed": seed,
                    "quintile": quintile + 1,
                    "bias": float(bias[group == quintile].mean()),
                }
            )

    # The ladder: the same task (S2, K2) on the other targets.
    ev = evals["S2"]
    for target in config["targets"]:
        if target == config["main_target"]:
            continue
        original = trained_model(config, ev["scenario"], target, "observational", N_MAIN, seed)
        edits("S2", target, ev, original, ["K2"], full=False)

    # Cross-check: regret of B0 when tau comes from Monte Carlo (as in the plan) instead of
    # the exact formula.
    ev = evals["S2"]
    original = trained_model(
        config, ev["scenario"], config["main_target"], "observational", N_MAIN, seed
    )
    tau_mc = true_effect_mc(
        ev["scenario"], ev["x"], make_rng(seed, "mc"), config["data"]["mc_draws"]
    )
    mc = policy_metrics(tau_mc, implied_effect(original, ev["x"]))
    add("S2", config["main_target"], "B0_mc_truth", n=N_MAIN, **mc)
    return {"rows": rows, "grid": grid_rows, "bias": bias_rows}


def choose_penalty(grid: pd.DataFrame, tolerance: float) -> tuple[float, pd.DataFrame]:
    """Largest penalty for which every K1/K2 target is hit within the tolerance on every seed.

    K3 is left out of the rule: an edit of the treatment column cannot reach both subgroup
    targets at any penalty (see the K3 rows of b3_penalty.csv and the README).
    """
    feasible = grid[grid["knowledge"].isin(["K1", "K2"])]
    worst = feasible.groupby("penalty")["target_error"].max()
    passing = worst[worst < tolerance]
    table = grid.groupby(["knowledge", "scenario", "penalty"])[
        ["target_error", "regret", "l2"]
    ].agg(["mean", "max"])
    return (float(passing.index.max()) if len(passing) else float("nan")), table


def main() -> None:
    config = load_config()
    out = results_dir()
    evals = {name: evaluation_sets(config, name) for name in config["scenarios"]}
    truth = {name: ev["truth"] for name, ev in evals.items()}
    (out / "truth.json").write_text(json.dumps(truth, indent=2))

    penalty = config["b3"]["penalty"]
    jobs = Parallel(n_jobs=len(config["seeds"]))(
        delayed(run_seed)(config, seed, evals, penalty) for seed in config["seeds"]
    )
    grid = pd.DataFrame([row for job in jobs for row in job["grid"]])
    grid.to_csv(out / "b3_penalty.csv", index=False)
    chosen, _ = choose_penalty(grid, config["b3"]["tolerance"])
    print(f"B3 penalty by the rule: {chosen:g} (config.yaml has {penalty})")
    if penalty is None or not np.isclose(chosen, penalty):
        print("Set b3.penalty in config.yaml to the value above and run again.")
        sys.exit(1 if penalty is None else 0)

    runs = pd.DataFrame([row for job in jobs for row in job["rows"]])
    runs.to_csv(out / "baseline_runs.csv", index=False)
    pd.DataFrame([row for job in jobs for row in job["bias"]]).to_csv(
        out / "bias_by_quintile.csv", index=False
    )
    keys = ["scenario", "target", "method", "knowledge", "n"]
    numeric = runs.select_dtypes("number").columns.drop(["seed", "n"])
    summary = runs.groupby(keys, dropna=False)[list(numeric)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(out / "baseline_summary.csv", index=False)
    print(f"wrote {len(runs)} rows to {out / 'baseline_runs.csv'}")


if __name__ == "__main__":
    main()
