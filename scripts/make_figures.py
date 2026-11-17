"""Figures from the CSV files in results/ (no computation, no cost)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from causal_edit import ROOT, load_config
from causal_edit.analysis import manipulation_summary, model_for
from causal_edit.baselines import b3_optimize, b6_sign_flip, k2
from causal_edit.harness import STATUS_OK, apply_edits, read_logs
from causal_edit.pipeline import covariate_sample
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
    pick,
    save_figure,
)
from causal_edit.scenarios import get_scenario


def one_pager_sentences(summary, llm_summary: pd.DataFrame | None = None) -> list[str]:
    small, large = pick(summary, "S2", "B1", n=1_000), pick(summary, "S2", "B1", n=100_000)
    b3, b7 = pick(summary, "S2", "B3", "K2"), pick(summary, "S2", "B7", "K2")
    b4, treat = pick(summary, "S2", "B4"), pick(summary, "S2", "treat_all")
    truth = json.loads((ROOT / "results" / "truth.json").read_text())["S2"]["ate"]
    third = (
        "These are baselines without any LLM: whether an LLM can make the edit from the sentence "
        "alone is the question of the study and is not answered here."
    )
    if llm_summary is not None and not llm_summary.empty:
        rows = llm_summary[
            (llm_summary["block"] == "main")
            & (llm_summary["scenario"] == "S2")
            & (llm_summary["knowledge_level"] == "K2")
            & (llm_summary["subset"] == "all")
        ]
        if len(rows):
            r = rows.iloc[0]
            third = (
                f"Given the sentence of external causal knowledge, the LLM editor (condition "
                f"{r['condition']}) reaches an implied average effect of "
                f"{r['ate_implied_mean']:+.2f} and policy regret {r['regret_mean']:.3f}."
            )
    return [
        "A 97-weight network trained on records in which sicker patients are treated more often "
        f"implies an average effect of {large['ate_implied_mean']:+.2f} at every sample size "
        f"(truth: {truth:+.2f}); in S2 its regret falls from {small['regret_mean']:.3f} to "
        f"{large['regret_mean']:.3f} between 1,000 and 100,000 patients and stops there, above the "
        f"{treat['regret_mean']:.3f} of treating everyone (mean of 5 seeds).",
        "Given only the published average effect, editing 16 weights by numerical optimization "
        f"brings regret to {b3['regret_mean']:.3f} and a shift of the output to "
        f"{b7['regret_mean']:.3f}; a model trained on 100,000 trial patients reaches "
        f"{b4['regret_mean']:.4f}.",
        third,
    ]


def _make_f4(config: dict, logs_dir: Path, figures: Path, truth: dict) -> None:
    records = [
        r
        for r in read_logs(sorted(logs_dir.glob("*.jsonl")))
        if r.get("block") == "main"
        and r.get("scenario") == "S2"
        and r.get("target") == "mlp16"
        and r.get("knowledge_level") == "K2"
        and r.get("status") == STATUS_OK
    ]
    if not records:
        return
    # Pick the run whose implied ATE is closest to the stated +0.08 (a typical calibrated edit).
    rec = min(
        records,
        key=lambda r: abs((r.get("implied_after_edit") or {}).get("average_effect", 0.0) - 0.08),
    )
    seed = int(rec["seed"])
    scenario = get_scenario("S2", config)
    original = model_for(config, scenario, "mlp16", seed, "original")
    llm_edited = apply_edits(original, rec["edits"])
    x_sample = covariate_sample(seed, config["data"]["m_covariates"])
    b3_edited, _ = b3_optimize(
        original, x_sample, k2(round(truth["S2"]["ate"], 2)), config["b3"]["penalty"]
    )
    b6_edited = b6_sign_flip(original)
    fig = figure_f4(original, llm_edited, b3_edited, b6_edited, rec.get("explanation") or "")
    save_figure(fig, figures, "F4_weight_deltas")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mock", action="store_true", help="draw from logs/mock/ into logs/mock/figures/"
    )
    args = parser.parse_args()

    config = load_config()
    results = ROOT / "results"
    summary = load_summary(results)
    truth = json.loads((results / "truth.json").read_text())

    llm_dir = (ROOT / "logs" / "mock") if args.mock else results
    logs_dir = (ROOT / "logs" / "mock") if args.mock else (ROOT / "logs")
    figures = (ROOT / "logs" / "mock" / "figures") if args.mock else (ROOT / "figures")

    llm_summary = (
        pd.read_csv(llm_dir / "llm_summary.csv") if (llm_dir / "llm_summary.csv").exists() else None
    )
    llm_runs = (
        pd.read_csv(llm_dir / "llm_runs.csv") if (llm_dir / "llm_runs.csv").exists() else None
    )

    for name, fig in [
        ("F1_more_data_does_not_fix_it", figure_f1(summary, llm_summary)),
        ("F5_trial_patients_equivalent", figure_f5(summary, llm_summary)),
        (
            "one_pager",
            figure_one_pager(summary, one_pager_sentences(summary, llm_summary), llm_summary),
        ),
    ]:
        save_figure(fig, figures, name)
        plt.close(fig)

    if llm_runs is not None and not llm_runs.empty:
        manip = manipulation_summary(llm_runs, truth["S2"]["ate"])
        if manip:
            fig = figure_f2(summary, manip)
            save_figure(fig, figures, "F2_manipulation_test")
            plt.close(fig)
    if llm_summary is not None and not llm_summary.empty:
        if "main" in set(llm_summary["block"]):
            fig = figure_f3(summary, llm_summary)
            save_figure(fig, figures, "F3_knowledge_granularity")
            plt.close(fig)
            _make_f4(config, logs_dir, figures, truth)
        if "ladder" in set(llm_summary["block"]):
            fig = figure_f6(summary, llm_summary)
            save_figure(fig, figures, "F6_target_ladder")
            plt.close(fig)
        if "s3" in set(llm_summary["block"]):
            fig = figure_f7(summary, llm_summary)
            save_figure(fig, figures, "F7_varying_bias_s3")
            plt.close(fig)

    print(f"figures written to {figures}")


if __name__ == "__main__":
    main()
