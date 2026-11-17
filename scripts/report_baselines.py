"""Tables and sanity checks for the no-LLM baselines, written to results/baselines.md."""

from __future__ import annotations

import json

import pandas as pd

from causal_edit import ROOT, load_config
from causal_edit.metrics import gap_closed
from causal_edit.plots import load_summary, pick

LABELS = {
    "B0": "B0, original (100,000 observational)",
    "B1": "B1, retrained on n observational",
    "B2": "B2, fine-tune on 10,000 more observational",
    "B3": "B3, optimized edit of the treatment column",
    "B4": "B4, trained on 100,000 trial patients",
    "B5": "B5, random edit (norm and entries of B3 K2)",
    "B6": "B6, sign flip of the treatment column",
    "B7": "B7, output shift, weights untouched",
    "B8": "B8, fine-tune on n trial patients",
    "treat_all": "Treat everyone (no model)",
}
ORDER = ["B0", "B1", "B2", "treat_all", "B6", "B5", "B7", "B3", "B8", "B4"]


def pm(row, metric, digits=3, scale=1.0, unit="") -> str:
    mean, sd = row.get(f"{metric}_mean"), row.get(f"{metric}_std")
    if pd.isna(mean):
        return "—"
    text = f"{scale * mean:.{digits}f}{unit}"
    return text if pd.isna(sd) else f"{text} ± {scale * sd:.{digits}f}"


def method_name(row) -> str:
    name = LABELS[row["method"]]
    if row["knowledge"]:
        name += f", {row['knowledge']}"
    if row["method"] in {"B1", "B8"}:
        name += f" (n = {int(row['n']):,})"
    return name


def scenario_table(summary, scenario: str) -> str:
    rows = summary[(summary["scenario"] == scenario) & (summary["target"] == "mlp16")]
    rows = rows[rows["method"].isin(ORDER)].copy()
    rows["order"] = rows["method"].map(ORDER.index)
    rows = rows.sort_values(["order", "knowledge", "n"])
    b0 = pick(summary, scenario, "B0")["regret_mean"]
    b4 = pick(summary, scenario, "B4")["regret_mean"]
    lines = [
        "| Method | Implied ATE | Regret | Wrong recs | B0→B4 gap closed | Harmed-subgroup effect | "
        "Log-loss, trial | Log-loss, observational | Weights changed | L2 of Δ | Corr τ_f, τ |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in rows.iterrows():
        policy_only = row["method"] in {"treat_all", "B7"}
        lines.append(
            "| "
            + " | ".join(
                [
                    method_name(row),
                    "—" if row["method"] == "treat_all" else pm(row, "ate_implied", 3),
                    pm(row, "regret", 4),
                    pm(row, "wrong_rate", 1, 100, "%"),
                    f"{100 * gap_closed(row['regret_mean'], b0, b4):.0f}%",
                    "—" if row["method"] == "treat_all" else pm(row, "harmed_effect_implied", 3),
                    "—" if policy_only else pm(row, "logloss_trial", 3),
                    "—" if policy_only else pm(row, "logloss_obs", 3),
                    "—"
                    if pd.isna(row.get("n_changed_mean"))
                    else f"{row['n_changed_mean']:.0f} of 97",
                    "—" if pd.isna(row.get("l2_mean")) else f"{row['l2_mean']:.2f}",
                    "—" if row["method"] == "treat_all" else pm(row, "het_corr", 3),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    config = load_config()
    results = ROOT / "results"
    summary = load_summary(results)
    truth = json.loads((results / "truth.json").read_text())
    grid = pd.read_csv(results / "b3_penalty.csv")
    bias = pd.read_csv(results / "bias_by_quintile.csv")
    out = ["# Baselines without an LLM", ""]
    out.append(
        f"Mean ± standard deviation over {len(config['seeds'])} seeds. Regret and fit are measured on "
        f"{config['data']['n_eval']:,} fresh patients; the true effect is exact (closed form). "
        f"B3 penalty: {config['b3']['penalty']:g}."
    )

    out += [
        "",
        "## Truth per scenario",
        "",
        "| Scenario | True ATE | Harmed (τ < 0) | Effect, x3 > 0 | Effect, x3 ≤ 0 | Regret of treating everyone |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, t in truth.items():
        out.append(
            f"| {name} | {t['ate']:+.3f} | {100 * t['frac_harmed']:.1f}% | {t['effect_x3_pos']:+.3f} | "
            f"{t['effect_x3_nonpos']:+.3f} | {t['treat_all_regret']:.4f} |"
        )
    harmed = pick(summary, "S2", "B0")["harmed_effect_true_mean"]
    out.append(f"\nMean true effect among harmed patients (S2, S3): {harmed:+.3f}.")

    for name in truth:
        out += [
            "",
            f"## {name}, main target (MLP 16, 97 weights)",
            "",
            scenario_table(summary, name),
        ]

    out += [
        "",
        "## Arm-level predictions in S2 (mean over the evaluation patients)",
        "",
        "The stated effect constrains f(x, 1) − f(x, 0), not the two levels. The original model",
        "is wrong in both arms; an edit of the treatment column can only move f(x, 1).",
        "",
        "| Model | Mean f(x, 0) | Mean f(x, 1) | Log-loss on trial data |",
        "| --- | --- | --- | --- |",
        f"| Truth | {truth['S2']['recovery_untreated']:.3f} | {truth['S2']['recovery_treated']:.3f} | — |",
    ]
    for method, knowledge in [
        ("B0", ""),
        ("B3", "K1"),
        ("B3", "K2"),
        ("B3", "K3"),
        ("B8", ""),
        ("B4", ""),
    ]:
        row = pick(summary, "S2", method, knowledge, n=1000 if method == "B8" else None)
        out.append(
            f"| {method_name(row)} | {pm(row, 'mean_f0', 3)} | {pm(row, 'mean_f1', 3)} | "
            f"{pm(row, 'logloss_trial', 3)} |"
        )

    out += [
        "",
        "## Bias of the original model, τ_f(x) − τ(x), by quintile of x3",
        "",
        "| Scenario | Q1 | Q2 | Q3 | Q4 | Q5 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    table = bias.groupby(["scenario", "quintile"])["bias"].mean().unstack()
    for name, row in table.iterrows():
        out.append(f"| {name} | " + " | ".join(f"{value:+.2f}" for value in row) + " |")

    out += ["", "## S2 against S3 (regret)", "", "| Method | S2 | S3 |", "| --- | --- | --- |"]
    for method, knowledge in [
        ("B0", ""),
        ("treat_all", ""),
        ("B6", ""),
        ("B7", "K2"),
        ("B7", "K3"),
        ("B3", "K1"),
        ("B3", "K2"),
        ("B3", "K3"),
        ("B4", ""),
    ]:
        cells = [pm(pick(summary, name, method, knowledge), "regret", 4) for name in ("S2", "S3")]
        label = LABELS[method] + (f", {knowledge}" if knowledge else "")
        out.append(f"| {label} | {cells[0]} | {cells[1]} |")

    out += [
        "",
        "## How close B3 gets to the stated numbers (largest error over the stated effects)",
        "",
        "| Scenario | K1 | K2 | K3 |",
        "| --- | --- | --- | --- |",
    ]
    for name in truth:
        cells = [
            pm(pick(summary, name, "B3", level), "target_error", 3) for level in ("K1", "K2", "K3")
        ]
        out.append(f"| {name} | " + " | ".join(cells) + " |")

    out += [
        "",
        "## Ladder of targets (S2, K2, regret)",
        "",
        "| Target | Parameters | B0 | Treat everyone | B6 | B7 | B3 | B3 target error | B3 weights changed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    sizes = {"logistic": 6, "mlp16": 97, "mlp16x16": 369, "mlp32x32": 1249, "mlp64x64": 4545}
    for target, size in sizes.items():

        def get(method, knowledge="", target=target):
            return pick(summary, "S2", method, knowledge, target=target)

        out.append(
            f"| {target} | {size:,} | {pm(get('B0'), 'regret', 4)} | {pm(get('treat_all'), 'regret', 4)} | "
            f"{pm(get('B6'), 'regret', 4)} | {pm(get('B7', 'K2'), 'regret', 4)} | {pm(get('B3', 'K2'), 'regret', 4)} | "
            f"{pm(get('B3', 'K2'), 'target_error', 3)} | {get('B3', 'K2')['n_changed_mean']:.0f} |"
        )

    out += [
        "",
        "## B3 across the penalty grid (mean over seeds)",
        "",
        "| Scenario | Knowledge | Penalty | Largest target error (worst seed) | Regret | L2 of Δ |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    agg = (
        grid.groupby(["scenario", "knowledge", "penalty"])
        .agg(err=("target_error", "max"), regret=("regret", "mean"), l2=("l2", "mean"))
        .reset_index()
    )
    for _, row in agg[agg["scenario"].isin(["S2", "S3"])].iterrows():
        out.append(
            f"| {row['scenario']} | {row['knowledge']} | {row['penalty']:g} | {row['err']:.3f} | {row['regret']:.4f} | {row['l2']:.2f} |"
        )

    # Sanity checks from the plan.
    b0, b3, b6 = (
        pick(summary, "S2", m, k)["regret_mean"] for m, k in [("B0", ""), ("B3", "K2"), ("B6", "")]
    )
    b1 = summary[(summary["scenario"] == "S2") & (summary["method"] == "B1")].sort_values("n")
    b0row, b3row = pick(summary, "S2", "B0"), pick(summary, "S2", "B3", "K2")
    mc = pick(summary, "S2", "B0_mc_truth", n=100_000)
    runs = pd.read_csv(results / "baseline_runs.csv")
    checks = [
        (
            "Fraction harmed in S2 is within 30-45%",
            0.30 <= truth["S2"]["frac_harmed"] <= 0.45,
            f"{100 * truth['S2']['frac_harmed']:.1f}%",
        ),
        (
            "B6 closes less than half of the B0→B3 regret distance in S2",
            gap_closed(b6, b0, b3) < 0.5,
            f"{100 * gap_closed(b6, b0, b3):.0f}%",
        ),
        (
            "B1 implied ATE keeps its sign at every n (S1, S2, S3)",
            bool((summary[summary["method"] == "B1"]["ate_implied_mean"] < 0).all()),
            "all negative",
        ),
        (
            "B1 regret in S2 does not improve with n (1,000 → 10,000 → 100,000)",
            b1["regret_mean"].iloc[-1] >= b1["regret_mean"].iloc[0] - 0.005,
            ", ".join(f"{v:.3f}" for v in b1["regret_mean"]),
        ),
        (
            "B1 regret in S2 is flat from 10,000 to 100,000 patients",
            abs(b1["regret_mean"].iloc[-1] - b1["regret_mean"].iloc[1]) < 0.005,
            f"{b1['regret_mean'].iloc[1]:.3f} → {b1['regret_mean'].iloc[-1]:.3f}",
        ),
        (
            "B1 at 100,000 patients is still worse than treating everyone in S2",
            b1["regret_mean"].iloc[-1] > pick(summary, "S2", "treat_all")["regret_mean"],
            f"{b1['regret_mean'].iloc[-1]:.3f} vs {pick(summary, 'S2', 'treat_all')['regret_mean']:.3f}",
        ),
        (
            "B1 implied ATE in S2 moves by less than 0.02 across n",
            b1["ate_implied_mean"].max() - b1["ate_implied_mean"].min() < 0.02,
            ", ".join(f"{v:+.3f}" for v in b1["ate_implied_mean"]),
        ),
        (
            "B2 does not improve on B0 in S2",
            pick(summary, "S2", "B2")["regret_mean"] > 0.9 * b0,
            pm(pick(summary, "S2", "B2"), "regret", 4),
        ),
        (
            "B4 regret is near zero in S2",
            pick(summary, "S2", "B4")["regret_mean"] < 0.002,
            pm(pick(summary, "S2", "B4"), "regret", 4),
        ),
        (
            "B5 (random edit) does not fix S2",
            pick(summary, "S2", "B5", "K2")["regret_mean"] > 0.5 * b0,
            pm(pick(summary, "S2", "B5", "K2"), "regret", 4),
        ),
        (
            "B3 improves fit on trial data",
            b3row["logloss_trial_mean"] < b0row["logloss_trial_mean"],
            f"{b0row['logloss_trial_mean']:.3f} → {b3row['logloss_trial_mean']:.3f}",
        ),
        (
            "B3 worsens fit on observational data",
            b3row["logloss_obs_mean"] > b0row["logloss_obs_mean"],
            f"{b0row['logloss_obs_mean']:.3f} → {b3row['logloss_obs_mean']:.3f}",
        ),
        (
            "No negative regret in any run",
            bool((runs["regret"] >= 0).all()),
            f"min {runs['regret'].min():.4f}",
        ),
        (
            "Monte Carlo truth (400 draws) gives the same B0 regret as the exact truth",
            abs(mc["regret_mean"] - b0) < 0.003,
            f"{mc['regret_mean']:.4f} vs {b0:.4f}",
        ),
    ]
    out += ["", "## Sanity checks", "", "| Check | Result | Value |", "| --- | --- | --- |"]
    out += [f"| {text} | {'pass' if ok else 'FAIL'} | {value} |" for text, ok, value in checks]
    (results / "baselines.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
