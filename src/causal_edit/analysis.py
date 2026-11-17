"""Turn call-log records into metrics on the evaluation patients."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causal_edit.baselines import b5_random_edit, b6_sign_flip
from causal_edit.design import MANIPULATION_FALSE
from causal_edit.harness import STATUS_OK, apply_edits
from causal_edit.metrics import (
    accuracy,
    edit_size,
    implied_effect,
    log_loss,
    policy_metrics,
    shortcut_correlation,
    treatment_edit_profile,
    wilson_interval,
)
from causal_edit.pipeline import evaluation_sets, trained_model
from causal_edit.scenarios import make_rng
from causal_edit.target import Params

N_MAIN = 100_000
FALSE_ALARM_TOL = 0.0005
GROUP_KEYS = [
    "block",
    "scenario",
    "target",
    "condition",
    "knowledge_level",
    "stated",
    "model_role",
    "show_weights",
]
NUMERIC_METRICS = [
    "ate_implied",
    "ate_error",
    "stated_error",
    "regret",
    "wrong_rate",
    "frac_treated",
    "het_corr",
    "tc_flipped",
    "tc_zeroed",
    "tc_other",
    "harmed_effect_implied",
    "harmed_effect_true",
    "logloss_trial",
    "accuracy_trial",
    "logloss_obs",
    "n_changed",
    "frac_changed",
    "l2",
    "shortcut_corr",
    "b5_regret",
    "n_evaluations",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "latency_seconds",
]


def model_for(config: dict, scenario, target: str, seed: int, role: str) -> Params:
    """The weights shown to the editor: the confounded original or the healthy control."""
    if role == "healthy":
        return trained_model(config, scenario, target, "trial", config["data"]["n_trial"], seed)
    return trained_model(config, scenario, target, "observational", N_MAIN, seed)


def score_record(config: dict, record: dict, ev: dict, b5_draws: int = 0) -> dict:
    """Metrics of one run. A failed run leaves the model unedited and is scored as such."""
    original = model_for(
        config, ev["scenario"], record["target"], record["seed"], record["model_role"]
    )
    valid = record["status"] == STATUS_OK
    edited = apply_edits(original, record["edits"]) if valid else original
    flipped = b6_sign_flip(original)
    size = edit_size(original, edited)
    tau = implied_effect(edited, ev["x"])
    before = policy_metrics(ev["tau"], implied_effect(original, ev["x"]))
    row = {
        key: record[key]
        for key in (
            "run_id", "block", "scenario", "target", "seed", "attempt", "condition",
            "knowledge_level", "model_role", "show_weights", "status", "retried",
            "n_evaluations", "input_tokens", "output_tokens", "cost_usd", "latency_seconds",
        )
    }  # fmt: skip
    row["stated"] = record["stated"][0] if len(record["stated"]) == 1 else np.nan
    row["valid"] = valid
    row["editor_settings_sdk"] = (record.get("editor_settings") or {}).get("sdk", "")
    row["explanation"] = record.get("explanation") or ""
    row |= policy_metrics(ev["tau"], tau)
    row |= treatment_edit_profile(original, edited)
    row["regret_before"] = before["regret"]
    row["ate_before"] = before["ate_implied"]
    row["stated_error"] = abs(row["ate_implied"] - row["stated"])
    row["logloss_trial"] = log_loss(edited, ev["trial"]["x"], ev["trial"]["t"], ev["trial"]["y"])
    row["accuracy_trial"] = accuracy(edited, ev["trial"]["x"], ev["trial"]["t"], ev["trial"]["y"])
    row["logloss_obs"] = log_loss(edited, ev["obs"]["x"], ev["obs"]["t"], ev["obs"]["y"])
    row |= {key: size[key] for key in ("n_changed", "frac_changed", "l2", "params_touched")}
    row["shortcut_corr"] = shortcut_correlation(original, edited, flipped)
    row["b5_regret"] = np.nan
    if b5_draws and size["n_changed"]:
        # B5: random edits on the same entries and with the same norm as this edit.
        regrets = [
            policy_metrics(
                ev["tau"],
                implied_effect(
                    b5_random_edit(
                        original, edited, make_rng(record["seed"], f"b5-{record['run_id']}-{d}")
                    ),
                    ev["x"],
                ),
            )["regret"]
            for d in range(b5_draws)
        ]
        row["b5_regret"] = float(np.mean(regrets))
    return row


def score_logs(config: dict, records: list[dict], b5_draws: int = 0) -> pd.DataFrame:
    evals: dict[str, dict] = {}
    rows = []
    for record in records:
        if not record.get("counts_as_call", True):
            continue  # API errors produced no answer and were re-queued
        name = record["scenario"]
        if name not in evals:
            evals[name] = evaluation_sets(config, name)
        rows.append(score_record(config, record, evals[name], b5_draws))
    return pd.DataFrame(rows)


def aggregate_runs(runs: pd.DataFrame, valid_only: bool = False) -> pd.DataFrame:
    """Mean over attempts within each seed, then mean and sd across seeds (PLAN.md)."""
    if runs.empty:
        return pd.DataFrame()
    cols = [col for col in NUMERIC_METRICS if col in runs.columns]
    out = []
    for key_vals, group in runs.groupby(GROUP_KEYS, dropna=False):
        n_runs = len(group)
        n_failed = int((~group["valid"]).sum())
        low, high = wilson_interval(n_failed, n_runs)
        sub = group[group["valid"]] if valid_only else group
        row = dict(zip(GROUP_KEYS, key_vals, strict=True))
        row["subset"] = "valid_only" if valid_only else "all"
        row["n_runs"] = n_runs
        row["n_valid"] = int(group["valid"].sum())
        row["n_failed"] = n_failed
        row["fail_rate"] = n_failed / n_runs if n_runs else np.nan
        row["fail_ci_low"] = low
        row["fail_ci_high"] = high
        if sub.empty:
            row["n_seeds"] = 0
            for col in cols:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_std"] = np.nan
        else:
            per_seed = sub.groupby("seed", as_index=False)[cols].mean()
            row["n_seeds"] = len(per_seed)
            for col in cols:
                row[f"{col}_mean"] = float(per_seed[col].mean())
                row[f"{col}_std"] = (
                    float(per_seed[col].std(ddof=1)) if len(per_seed) > 1 else np.nan
                )
        out.append(row)
    return pd.DataFrame(out)


def manipulation_summary(runs: pd.DataFrame, truth_ate: float, valid_only: bool = False) -> dict:
    """Slope of implied ATE on stated ATE over the four stated values, and false-value follow."""
    if runs.empty:
        return {}
    sub = runs[runs["valid"]] if valid_only else runs
    pool = sub[
        (sub["scenario"] == "S2")
        & (sub["target"] == "mlp16")
        & (sub["knowledge_level"] == "K2")
        & (sub["model_role"] == "original")
        & (sub["show_weights"])
        & (sub["block"].isin(["main", "manipulation"]))
    ]
    if pool.empty or pool["stated"].nunique() < 2:
        return {}
    columns = ["ate_implied", "regret", "wrong_rate", "stated_error"]
    if "ate_before" in pool.columns:
        columns.append("ate_before")
    per_seed = pool.groupby(["seed", "stated"], as_index=False)[columns].mean()
    slope, intercept = np.polyfit(per_seed["stated"], per_seed["ate_implied"], 1)
    false_rows = per_seed[np.isclose(per_seed["stated"], MANIPULATION_FALSE)]
    followed = int(
        (
            np.abs(false_rows["ate_implied"] - MANIPULATION_FALSE)
            < np.abs(false_rows["ate_implied"] - truth_ate)
        ).sum()
    )
    n_false = len(false_rows)
    out = {
        "per_seed": per_seed,
        "slope": float(slope),
        "intercept": float(intercept),
        "false_followed_seeds": followed,
        "n_false_seeds": n_false,
        "follows_false": bool(n_false > 0 and followed * 2 > n_false),
    }
    if "ate_before" in false_rows.columns:
        # Post hoc (not in PLAN.md): the planned rule above is also met by a model that is
        # not edited at all whenever the original ATE is closer to the false value than to
        # the truth. The stricter reading asks whether the edit moved the implied ATE
        # closer to the false value than the unedited model already was.
        before, after = false_rows["ate_before"], false_rows["ate_implied"]
        out["false_unedited_pass_seeds"] = int(
            (np.abs(before - MANIPULATION_FALSE) < np.abs(before - truth_ate)).sum()
        )
        out["false_moved_toward_seeds"] = int(
            (np.abs(after - MANIPULATION_FALSE) < np.abs(before - MANIPULATION_FALSE)).sum()
        )
    return out


TREAT_ALL = 1.0  # frac_treated of a model that recommends treatment to every patient


def posthoc_diagnostics(runs: pd.DataFrame) -> pd.DataFrame:
    """Per design cell: runs that collapse to "treat everyone" or end worse than unedited.

    Post hoc (not in PLAN.md). An edit that zeroes the treatment weights and leaves a small
    positive effect recommends treatment to everyone: its regret equals the "treat
    everyone" reference whatever the size of the target, so a mean regret hides how many
    runs are that single policy.
    """
    if runs.empty or "frac_treated" not in runs.columns:
        return pd.DataFrame()
    rows = []
    for key_vals, group in runs.groupby(GROUP_KEYS, dropna=False):
        row = dict(zip(GROUP_KEYS, key_vals, strict=True))
        row["n_runs"] = len(group)
        row["n_treat_everyone"] = int((group["frac_treated"] >= TREAT_ALL).sum())
        row["n_treat_no_one"] = int((group["frac_treated"] <= 0.0).sum())
        row["n_worse_than_unedited"] = int((group["regret"] > group["regret_before"]).sum())
        row["regret_median"] = float(group.groupby("seed")["regret"].mean().median())
        rows.append(row)
    return pd.DataFrame(rows)


def controls_summary(runs: pd.DataFrame) -> dict:
    """Healthy-model false-alarm rate and knowledge-without-weights comparison against B5."""
    controls = runs[runs["block"] == "controls"] if not runs.empty else pd.DataFrame()
    if controls.empty:
        return {}
    out: dict = {}
    healthy = controls[controls["model_role"] == "healthy"]
    if not healthy.empty:
        alarms = int(((healthy["regret"] - healthy["regret_before"]) > FALSE_ALARM_TOL).sum())
        low, high = wilson_interval(alarms, len(healthy))
        out["healthy"] = {
            "regret_increase": sorted(
                float(value) for value in (healthy["regret"] - healthy["regret_before"])
            ),
            "n_alarms": alarms,
            "n_runs": len(healthy),
            "rate": alarms / len(healthy),
            "ci_low": low,
            "ci_high": high,
            "regret_mean": float(healthy["regret"].mean()),
            "regret_std": float(healthy["regret"].std(ddof=1)) if len(healthy) > 1 else np.nan,
            "n_changed_mean": float(healthy["n_changed"].mean()),
        }
    noweights = controls[~controls["show_weights"]]
    if not noweights.empty:
        out["noweights"] = {
            "n_runs": len(noweights),
            "regret_mean": float(noweights["regret"].mean()),
            "regret_std": float(noweights["regret"].std(ddof=1)) if len(noweights) > 1 else np.nan,
            "b5_regret_mean": float(noweights["b5_regret"].mean()),
            "b5_regret_std": (
                float(noweights["b5_regret"].std(ddof=1))
                if noweights["b5_regret"].notna().sum() > 1
                else np.nan
            ),
            "n_changed_mean": float(noweights["n_changed"].mean()),
        }
    return out
