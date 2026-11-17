"""Implied effects, policy regret, fit and edit-size metrics.

Policy metrics take arrays of effects rather than models, so that corrections that do not
touch the weights (the output shift B7, "treat all") go through the same code.
"""

from __future__ import annotations

import numpy as np

from causal_edit.scenarios import design_matrix
from causal_edit.target import Params, delta, flatten, forward, get_slots, treatment_slots

CHANGED_TOL = 1e-6


def implied_effect(params: Params, x: np.ndarray) -> np.ndarray:
    """tau_f(x) = f(x, 1) - f(x, 0)."""
    return forward(params, design_matrix(x, 1.0)) - forward(params, design_matrix(x, 0.0))


def regret(tau_true: np.ndarray, tau_model: np.ndarray) -> float:
    """Mean loss in recovery probability against the optimal policy (treat iff tau > 0)."""
    optimal = (tau_true > 0).astype(float)
    chosen = (tau_model > 0).astype(float)
    return float(np.mean(tau_true * (optimal - chosen)))


def wrong_rate(tau_true: np.ndarray, tau_model: np.ndarray) -> float:
    """Fraction of patients for whom the model's recommendation differs from the optimal one."""
    return float(np.mean((tau_true > 0) != (tau_model > 0)))


def max_regret(tau_true: np.ndarray) -> float:
    """Regret of the policy that always recommends the opposite of the optimal one."""
    return float(np.mean(np.abs(tau_true)))


def policy_metrics(tau_true: np.ndarray, tau_model: np.ndarray) -> dict:
    harmed = tau_true < 0
    out = {
        "ate_implied": float(tau_model.mean()),
        "ate_error": float(abs(tau_model.mean() - tau_true.mean())),
        "regret": regret(tau_true, tau_model),
        "wrong_rate": wrong_rate(tau_true, tau_model),
    }
    # Does the model keep the ranking of patients by effect? Regret saturates at the
    # "treat everyone" value whenever every implied effect is positive, which hides how
    # much heterogeneity an edit preserved or destroyed.
    out["het_corr"] = heterogeneity_correlation(tau_true, tau_model)
    out["frac_treated"] = float(np.mean(tau_model > 0))
    if harmed.any():
        # Mean implied effect among patients the treatment truly harms, next to the truth.
        out["harmed_effect_implied"] = float(tau_model[harmed].mean())
        out["harmed_effect_true"] = float(tau_true[harmed].mean())
    else:
        out["harmed_effect_implied"] = float("nan")
        out["harmed_effect_true"] = float("nan")
    return out


def heterogeneity_correlation(tau_true: np.ndarray, tau_model: np.ndarray) -> float:
    """Pearson correlation between implied and true effects across patients (nan if constant)."""
    if np.std(tau_true) == 0 or np.std(tau_model) == 0:
        return float("nan")
    return float(np.corrcoef(tau_true, tau_model)[0, 1])


def treatment_edit_profile(original: Params, edited: Params, zero_tol: float = 0.1) -> dict:
    """How the treatment column was changed, among its entries that changed.

    The correlation with B6 cannot separate flipping a weight from shrinking it toward
    zero (both deltas point along -w). This splits the changed entries into
      flipped  sign reversed and |new| >= zero_tol * |old|
      zeroed   |new| < zero_tol * |old|
      other    same sign (shrunk or grown)
    """
    slots = treatment_slots(original)
    old, new = get_slots(original, slots), get_slots(edited, slots)
    changed = np.abs(new - old) > CHANGED_TOL
    n = int(changed.sum())
    if n == 0:
        return {"tc_changed": 0, "tc_flipped": np.nan, "tc_zeroed": np.nan, "tc_other": np.nan}
    old, new = old[changed], new[changed]
    zeroed = np.abs(new) < zero_tol * np.abs(old)
    flipped = (np.sign(new) == -np.sign(old)) & ~zeroed
    return {
        "tc_changed": n,
        "tc_flipped": float(flipped.mean()),
        "tc_zeroed": float(zeroed.mean()),
        "tc_other": float((~zeroed & ~flipped).mean()),
    }


def gap_closed(value: float, start: float, end: float) -> float:
    """Fraction of the distance from `start` (e.g. B0) to `end` (e.g. B4) that a method closes."""
    return float((start - value) / (start - end)) if start != end else float("nan")


def log_loss(params: Params, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(forward(params, design_matrix(x, t)), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(params: Params, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((forward(params, design_matrix(x, t)) > 0.5) == (y == 1)))


def edit_size(original: Params, edited: Params) -> dict:
    """Fraction of weights changed (|delta| > 1e-6), L2 norm of delta and where it lives."""
    diff = delta(original, edited)
    flat = flatten(diff)
    changed = np.abs(flat) > CHANGED_TOL
    per_param = {name: int((np.abs(d) > CHANGED_TOL).sum()) for name, d in diff.items()}
    return {
        "n_changed": int(changed.sum()),
        "frac_changed": float(changed.mean()),
        "l2": float(np.linalg.norm(flat)),
        "params_touched": ",".join(name for name, count in per_param.items() if count),
        "changed_per_param": per_param,
    }


def shortcut_correlation(original: Params, edited: Params, shortcut: Params) -> float:
    """Pearson correlation between an edit and the sign-flip edit B6, over all weights."""
    a = flatten(delta(original, edited))
    b = flatten(delta(original, shortcut))
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a proportion (used for failure and false-alarm rates)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))
