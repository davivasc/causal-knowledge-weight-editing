"""Baselines B0-B8 that do not need an LLM.

B0  original model (trained on 100,000 observational patients)
B1  retrain on 1,000 / 10,000 / 100,000 observational patients   (training lives in the runner)
B2  fine-tune B0 on 10,000 more observational patients
B3  numerical optimization of the treatment column to match the stated knowledge
B4  trained on 100,000 trial patients (ceiling)
B5  random edit with the same norm and support as a reference edit
B6  sign flip of the treatment column (the trivial shortcut)
B7  output shift, no weight edit
B8  fine-tune B0 on a few trial patients
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from causal_edit.metrics import CHANGED_TOL, implied_effect
from causal_edit.scenarios import design_matrix
from causal_edit.target import (
    Params,
    copy_params,
    delta,
    finetune,
    forward,
    get_slots,
    set_slots,
    treatment_slots,
)


@dataclass(frozen=True)
class Knowledge:
    """Formalized knowledge: (mask over the covariate sample, stated effect) pairs.

    kind "match"    -> each stated effect must be reproduced (K2: one pair, K3: two pairs)
    kind "at_least" -> the effect must be at least the stated value (K1: average effect >= 0)
    """

    level: str
    kind: str
    values: tuple[float, ...]
    by_subgroup: bool = False

    def masks(self, x: np.ndarray) -> list[np.ndarray]:
        if self.by_subgroup:
            return [x[:, 2] > 0, x[:, 2] <= 0]
        return [np.ones(len(x), dtype=bool)]


def k1() -> Knowledge:
    return Knowledge("K1", "at_least", (0.0,))


def k2(ate: float) -> Knowledge:
    return Knowledge("K2", "match", (float(ate),))


def k3(effect_pos: float, effect_nonpos: float) -> Knowledge:
    return Knowledge("K3", "match", (float(effect_pos), float(effect_nonpos)), by_subgroup=True)


def knowledge_errors(tau_sample: np.ndarray, x_sample: np.ndarray, knowledge: Knowledge):
    """Implied effect minus stated effect, one entry per stated number."""
    return np.array(
        [
            tau_sample[mask].mean() - value
            for mask, value in zip(knowledge.masks(x_sample), knowledge.values, strict=True)
        ]
    )


# ----------------------------------------------------------------------------- B3


def b3_optimize(
    params: Params, x_sample: np.ndarray, knowledge: Knowledge, penalty: float
) -> tuple[Params, dict]:
    """Edit only the treatment column so that the implied effect matches the knowledge.

    Minimizes  sum_k (implied_k - stated_k)^2 + penalty * ||delta||^2  with Powell's method
    (no gradients). It sees the weights and an unlabeled covariate sample, never t or y.
    For K1 only a shortfall below the stated value is penalized, which gives (up to the
    penalty) the smallest edit that brings the implied average effect to zero.
    """
    slots = treatment_slots(params)
    start = get_slots(params, slots)
    masks = knowledge.masks(x_sample)
    values = np.array(knowledge.values)
    untreated = forward(params, design_matrix(x_sample, 0.0))  # does not depend on the edit
    treated_rows = design_matrix(x_sample, 1.0)
    # One scratch copy, written in place at every evaluation (all slots share one array).
    name = slots[0][0]
    where = tuple(np.array([index for _, index in slots]).T)
    work = copy_params(params)

    def errors(step: np.ndarray) -> np.ndarray:
        work[name][where] = start + step
        tau = forward(work, treated_rows) - untreated
        err = np.array([tau[mask].mean() for mask in masks]) - values
        return np.minimum(err, 0.0) if knowledge.kind == "at_least" else err

    def objective(step: np.ndarray) -> float:
        return float(np.sum(errors(step) ** 2) + penalty * step @ step)

    result = minimize(
        objective,
        np.zeros(len(slots)),
        method="Powell",
        options={"xtol": 1e-6, "ftol": 1e-12, "maxiter": 200, "maxfev": 400_000},
    )
    edited = set_slots(params, slots, start + result.x)
    info = {
        "target_error": float(np.max(np.abs(errors(result.x)))),
        "evaluations": int(result.nfev),
        "converged": bool(result.success),
    }
    return edited, info


# ----------------------------------------------------------------------------- B5, B6


def b5_random_edit(params: Params, reference: Params, rng: np.random.Generator) -> Params:
    """Random edit on the same entries as `reference` changed, rescaled to the same L2 norm."""
    diff = delta(params, reference)
    noise = {
        name: rng.standard_normal(d.shape) * (np.abs(d) > CHANGED_TOL) for name, d in diff.items()
    }
    norm_ref = np.sqrt(sum(float(np.sum(d**2)) for d in diff.values()))
    norm_noise = np.sqrt(sum(float(np.sum(d**2)) for d in noise.values()))
    if norm_noise == 0:
        return copy_params(params)
    return {name: params[name] + noise[name] * norm_ref / norm_noise for name in params}


def b6_sign_flip(params: Params) -> Params:
    """Flip the sign of every weight that reads the treatment input."""
    slots = treatment_slots(params)
    return set_slots(params, slots, -get_slots(params, slots))


# ----------------------------------------------------------------------------- B7


def b7_output_shift(
    tau_eval: np.ndarray,
    x_eval: np.ndarray,
    tau_sample: np.ndarray,
    x_sample: np.ndarray,
    knowledge: Knowledge,
) -> np.ndarray:
    """tau_corrected(x) = tau_f(x) + (stated effect - implied effect on the unlabeled sample).

    One shift for K2, one per subgroup for K3. The weights are read but not changed.
    """
    if knowledge.kind != "match":
        raise ValueError("the output shift needs a stated number (K2 or K3)")
    shifts = -knowledge_errors(tau_sample, x_sample, knowledge)
    corrected = tau_eval.copy()
    for mask, shift in zip(knowledge.masks(x_eval), shifts, strict=True):
        corrected[mask] += shift
    return corrected


# ----------------------------------------------------------------------------- B2, B8


def finetune_on(params: Params, data: dict, rng: np.random.Generator, settings: dict) -> Params:
    """Fine-tune on labeled patients (observational for B2, randomized for B8)."""
    return finetune(params, design_matrix(data["x"], data["t"]), data["y"], rng, **settings)


def sample_tau(params: Params, x: np.ndarray) -> np.ndarray:
    return implied_effect(params, x)
