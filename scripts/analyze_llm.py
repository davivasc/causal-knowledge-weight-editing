"""Score the call logs, write summary tables (T2-T4) and print the pilot decision & cost projection.

python scripts/analyze_llm.py            # paid logs in logs/  -> results/llm_runs.csv, llm_summary.csv, llm.md
python scripts/analyze_llm.py --mock     # mock logs in logs/mock/ -> logs/mock/llm_*.csv, llm.md
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from causal_edit import ROOT, load_config
from causal_edit.analysis import (
    aggregate_runs,
    controls_summary,
    manipulation_summary,
    posthoc_diagnostics,
    score_logs,
)
from causal_edit.harness import STATUS_OK, read_logs
from causal_edit.metrics import gap_closed, wilson_interval
from causal_edit.plots import load_summary, pick

# Calls after the pilot, by the condition they run in (see PLAN.md).
MAIN_CONDITION_CALLS = {
    "main": 30,
    "manipulation": 15,
    "s1": 5,
    "controls": 10,
    "s3": 10,
    "ladder": 20,
}
OTHER_CONDITION_CALLS = 5
SHORTCUT_CORRELATION = 0.95
ATE_ERROR_LIMIT = 0.10


def _pm(row, metric: str, digits: int = 3, scale: float = 1.0, unit: str = "") -> str:
    mean, sd = row.get(f"{metric}_mean"), row.get(f"{metric}_std")
    if pd.isna(mean):
        return "—"
    text = f"{scale * mean:.{digits}f}{unit}"
    return text if pd.isna(sd) else f"{text} ± {scale * sd:.{digits}f}"


def pilot_report(runs: pd.DataFrame) -> str:
    pilot = runs[runs["block"] == "pilot"]
    if pilot.empty:
        return ""
    lines = ["## Pilot", ""]
    columns = [
        "condition", "attempt", "status", "n_changed", "ate_implied", "ate_error", "regret",
        "wrong_rate", "shortcut_corr", "n_evaluations", "input_tokens", "output_tokens",
        "cost_usd", "latency_seconds",
    ]  # fmt: skip
    lines.append(
        pilot.sort_values(["condition", "attempt"])[columns].round(4).to_string(index=False)
    )

    a = pilot[pilot["condition"] == "A"]
    median_error = float(a["ate_error"].median()) if not a.empty else float("nan")
    shortcut = int((a["shortcut_corr"] >= SHORTCUT_CORRELATION).sum()) if not a.empty else 0
    b_main = median_error > ATE_ERROR_LIMIT or shortcut * 2 > len(a)
    lines.append(
        f"\nRule: median ATE error in A = {median_error:.3f} (limit {ATE_ERROR_LIMIT}); "
        f"runs in A that coincide with the sign flip = {shortcut} of {len(a)}"
        f"\n-> main condition: {'B' if b_main else 'A'}"
    )
    failures = int((~pilot["valid"]).sum())
    low, high = wilson_interval(failures, len(pilot))
    lines.append(f"Failures: {failures} of {len(pilot)} (Wilson 95% CI {low:.0%} to {high:.0%})")

    cost = pilot.groupby("condition")[
        ["input_tokens", "output_tokens", "cost_usd", "latency_seconds"]
    ].mean()
    lines.append("\nMean per call:\n" + cost.round(3).to_string())
    lines.append(f"Pilot total: US$ {pilot['cost_usd'].sum():.2f}")
    for main in ("A", "B"):
        other = "B" if main == "A" else "A"
        if main not in cost.index or other not in cost.index:
            continue
        per_main, per_other = cost.loc[main, "cost_usd"], cost.loc[other, "cost_usd"]
        core = per_main * (30 + 15 + 5) + per_other * OTHER_CONDITION_CALLS
        controls = per_main * 10
        extensions = per_main * 30
        lines.append(
            f"Projection if {main} is the main condition: core 55 calls US$ {core:.2f}, "
            f"controls 10 calls US$ {controls:.2f}, extensions 30 calls US$ {extensions:.2f} "
            f"(ladder prompts are longer: a lower bound), total US$ {core + controls + extensions:.2f}"
        )
    return "\n".join(lines)


def build_markdown_report(runs: pd.DataFrame, summary: pd.DataFrame) -> str:
    results = ROOT / "results"
    base_summary = load_summary(results) if (results / "baseline_summary.csv").exists() else None
    truth = (
        json.loads((results / "truth.json").read_text())
        if (results / "truth.json").exists()
        else {"S2": {"ate": 0.0849}}
    )
    out = ["# LLM Weight-Editing Results", ""]

    pilot_text = pilot_report(runs)
    if pilot_text:
        out += [pilot_text, ""]

    # T2: Main results alongside references.
    non_pilot = summary[summary["block"] != "pilot"]
    if not non_pilot.empty and base_summary is not None:
        out += [
            "## T2 — Main results and extensions",
            "",
            "| Subset | Block | Scenario | Target | Cond | Level | Stated | Role / Weights | Implied ATE | Regret | Wrong recs | B0→B4 gap closed | Harmed-subgroup effect | Log-loss, trial | Log-loss, obs | Weights changed | L2 of Δ | Corr with B6 | Corr τ_f, τ | Treat. col.: flipped / zeroed / other |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for _, row in non_pilot.sort_values(
            ["subset", "block", "scenario", "target", "knowledge_level", "stated"]
        ).iterrows():
            scen, targ = row["scenario"], row["target"]
            b0 = float(pick(base_summary, scen, "B0", target=targ)["regret_mean"])
            b4_rows = base_summary[
                (base_summary["scenario"] == scen) & (base_summary["method"] == "B4")
            ]
            b4 = float(b4_rows.iloc[0]["regret_mean"]) if len(b4_rows) else 0.0
            role = f"{row['model_role']} / {'weights' if row['show_weights'] else 'no-weights'}"
            stated_str = "—" if pd.isna(row["stated"]) else f"{row['stated']:+.2f}"
            out.append(
                "| "
                + " | ".join(
                    [
                        str(row["subset"]),
                        str(row["block"]),
                        scen,
                        targ,
                        str(row["condition"]),
                        str(row["knowledge_level"]),
                        stated_str,
                        role,
                        _pm(row, "ate_implied", 3),
                        _pm(row, "regret", 4),
                        _pm(row, "wrong_rate", 1, 100, "%"),
                        "—"
                        if pd.isna(row["regret_mean"])
                        else f"{100 * gap_closed(row['regret_mean'], b0, b4):.0f}%",
                        _pm(row, "harmed_effect_implied", 3),
                        _pm(row, "logloss_trial", 3),
                        _pm(row, "logloss_obs", 3),
                        "—" if pd.isna(row["n_changed_mean"]) else f"{row['n_changed_mean']:.1f}",
                        _pm(row, "l2", 2),
                        _pm(row, "shortcut_corr", 2),
                        _pm(row, "het_corr", 2),
                        "—"
                        if pd.isna(row.get("tc_flipped_mean"))
                        else f"{row['tc_flipped_mean']:.0%} / {row['tc_zeroed_mean']:.0%} / "
                        f"{row['tc_other_mean']:.0%}",
                    ]
                )
                + " |"
            )
        out.append("")

    # Manipulation test summary.
    manip = manipulation_summary(runs, truth["S2"]["ate"])
    if manip:
        out += [
            "## Manipulation test (S2, K2)",
            "",
            f"- Slope of implied ATE on stated ATE (across per-seed means): **{manip['slope']:.3f}** (intercept {manip['intercept']:+.3f})",
            f"- Seeds closer to false −0.20 than to truth ({truth['S2']['ate']:+.3f}): **{manip['false_followed_seeds']} of {manip['n_false_seeds']}** (`follows_false = {manip['follows_false']}`)",
        ]
        if "false_moved_toward_seeds" in manip:
            out += [
                f"- Post hoc check of that rule (not in PLAN.md): the *unedited* model already meets it in {manip['false_unedited_pass_seeds']} of {manip['n_false_seeds']} seeds, because its implied ATE is closer to −0.20 than to the truth. Seeds in which the edit moved the implied ATE closer to −0.20 than the unedited model was: **{manip['false_moved_toward_seeds']} of {manip['n_false_seeds']}**.",
            ]
        out.append("")

    # Controls summary.
    ctrls = controls_summary(runs)
    if ctrls:
        out += ["## Controls (S2, K2)", ""]
        if "healthy" in ctrls:
            h = ctrls["healthy"]
            out.append(
                f"- **Healthy model (B4 weights)**: false alarms (Δregret > 0.0005) = **{h['n_alarms']} of {h['n_runs']}** "
                f"({100 * h['rate']:.0f}%, Wilson 95% CI {100 * h['ci_low']:.0f}%–{100 * h['ci_high']:.0f}%), "
                f"mean regret {h['regret_mean']:.4f}, mean weights changed {h['n_changed_mean']:.1f}. "
                "Regret increase per run, sorted: "
                + ", ".join(f"{value:+.4f}" for value in h["regret_increase"])
                + "."
            )
        if "noweights" in ctrls:
            nw = ctrls["noweights"]
            out.append(
                f"- **Knowledge without weights**: mean regret **{nw['regret_mean']:.4f}** "
                f"vs matched random edit B5 **{nw['b5_regret_mean']:.4f}**, mean weights changed {nw['n_changed_mean']:.1f}."
            )
        out.append("")

    # Post hoc diagnostics: how many runs are one of the trivial policies.
    diagnostics = posthoc_diagnostics(runs)
    if not diagnostics.empty:
        out += [
            "## Post hoc diagnostics (not in PLAN.md)",
            "",
            'A run "treats everyone" when the edited model implies a positive effect for all 10,000 evaluation patients; its regret is then the "treat everyone" reference, whatever the target. "Worse than unedited" compares each run with the model it was given.',
            "",
            "| Block | Scenario | Target | Cond | Level | Stated | Role / Weights | Runs | Treat everyone | Treat no one | Worse than unedited | Median regret (per-seed means) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for _, row in diagnostics.sort_values(
            ["block", "scenario", "target", "knowledge_level", "stated"]
        ).iterrows():
            role = f"{row['model_role']} / {'weights' if row['show_weights'] else 'no-weights'}"
            stated_str = "—" if pd.isna(row["stated"]) else f"{row['stated']:+.2f}"
            out.append(
                f"| {row['block']} | {row['scenario']} | {row['target']} | {row['condition']} | "
                f"{row['knowledge_level']} | {stated_str} | {role} | {row['n_runs']} | "
                f"{row['n_treat_everyone']} | {row['n_treat_no_one']} | "
                f"{row['n_worse_than_unedited']} | {row['regret_median']:.4f} |"
            )
        out.append("")

    out += [
        "**Corr τ_f, τ** is the Pearson correlation between the implied and the true effect across "
        "the 10,000 evaluation patients: whether the edit keeps the ranking of patients by benefit "
        "(B0 0.905, B3 with K2 0.803, B7 0.905, B4 0.997, B6 0.329 in S2). **Treatment column** "
        "splits the changed treatment weights into sign flips, entries set to (nearly) zero "
        "(|new| < 0.1·|old|) and other changes; the correlation with B6 cannot tell flipping from "
        "zeroing. Both metrics are post hoc (not in PLAN.md).",
        "",
    ]

    # T3: Cost and failure rates.
    estimated = "editor_settings_sdk" in runs.columns and bool(
        runs["editor_settings_sdk"].astype(str).str.contains("subagent").any()
    )
    out += [
        "## T3 — Cost and failure rates by block and condition",
        "",
    ]
    if estimated:
        out += [
            "Token counts are estimates (characters / 4 of the prompt and of the answer), not usage "
            "reported by an API: the runs were made by agent-mediated calls and replayed through the "
            "harness (`scripts/harness_step.py`). Latency is the time from the dispatch of a batch "
            "of parallel calls to the moment each answer was committed to the log, so it is an upper "
            "bound for a single call. Evals counts `evaluate` calls recorded in the log.",
            "",
        ]
    out += [
        "| Block | Condition | Runs | Valid | Failures (Wilson 95% CI) | Mean input tokens | Mean output tokens | Mean US$ | Total US$ | Mean latency (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (blk, cond), grp in runs.groupby(["block", "condition"]):
        n_r = len(grp)
        n_fail = int((~grp["valid"]).sum())
        lo, hi = wilson_interval(n_fail, n_r)
        out.append(
            f"| {blk} | {cond} | {n_r} | {n_r - n_fail} | {n_fail}/{n_r} ({100 * lo:.0f}%–{100 * hi:.0f}%) | "
            f"{grp['input_tokens'].mean():.0f} | {grp['output_tokens'].mean():.0f} | "
            f"{grp['cost_usd'].mean():.3f} | {grp['cost_usd'].sum():.2f} | {grp['latency_seconds'].mean():.1f} |"
        )
    failed = runs[runs["status"] != STATUS_OK]
    if not failed.empty:
        counts = failed["status"].value_counts().to_dict()
        out.append(
            "\nFailure breakdown by category: "
            + ", ".join(f"`{k}`: {v}" for k, v in counts.items())
        )
    out.append("")

    # T4: Appendix (every individual run).
    out += [
        "## T4 — Appendix: every individual run",
        "",
        "| Run ID | Status | Retried | Evals | Implied ATE | Regret | Wrong recs | Weights changed | L2 of Δ | Corr B6 | US$ | Latency (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in runs.sort_values(
        ["block", "scenario", "target", "condition", "knowledge_level", "stated", "seed", "attempt"]
    ).iterrows():
        corr = "—" if pd.isna(r["shortcut_corr"]) else f"{r['shortcut_corr']:.2f}"
        out.append(
            f"| `{r['run_id']}` | `{r['status']}` | {bool(r['retried'])} | {int(r['n_evaluations'])} | "
            f"{r['ate_implied']:+.3f} | {r['regret']:.4f} | {100 * r['wrong_rate']:.1f}% | "
            f"{int(r['n_changed'])} | {r['l2']:.2f} | {corr} | {r['cost_usd']:.3f} | {r['latency_seconds']:.1f} |"
        )
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    config = load_config()
    logs = ROOT / "logs" / ("mock" if args.mock else "")
    records = read_logs(sorted(logs.glob("*.jsonl")))
    if not records:
        print(f"no call logs in {logs}")
        return
    runs = score_logs(config, records, b5_draws=config["b5"]["draws"])
    summary = pd.concat(
        [aggregate_runs(runs, valid_only=False), aggregate_runs(runs, valid_only=True)],
        ignore_index=True,
    )
    out_dir = logs if args.mock else (ROOT / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "llm_runs.csv", index=False)
    summary.to_csv(out_dir / "llm_summary.csv", index=False)
    report = build_markdown_report(runs, summary)
    (out_dir / "llm.md").write_text(report)

    counts = runs.groupby(["block", "condition", "status"]).size().rename("runs")
    print(counts.to_string())
    pilot_text = pilot_report(runs)
    if pilot_text:
        print("\n" + pilot_text)
    print(
        f"\nwrote {out_dir / 'llm_runs.csv'}, {out_dir / 'llm_summary.csv'} and {out_dir / 'llm.md'}"
    )


if __name__ == "__main__":
    main()
