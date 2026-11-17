"""Simulated scenarios S1-S3 and the true treatment effect.

Notation: x are the three observed covariates, s is severity (it drives both treatment
and outcome and is NOT a model input: the unmeasured confounder), t is treatment and
y is a binary outcome (1 = recovery).

    y = 1{ severity*s + (base_effect + het_effect*x3)*t + c1*x1 + c2*x2 + noise_sd*eps > 0 }

Observational data: sicker patients are treated more often. Trial data: t ~ Bernoulli(0.5).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from scipy import integrate
from scipy.special import expit
from scipy.stats import norm


@dataclass(frozen=True)
class Scenario:
    name: str
    base_effect: float
    het_effect: float
    propensity: str = "constant"  # "constant" or "varying" (S3)
    strength: float = 3.0
    slope: float = 2.0
    severity: float = -1.5
    x1: float = 0.7
    x2: float = -0.5
    noise_sd: float = 0.5

    def prognosis(self, x: np.ndarray) -> np.ndarray:
        """Part of the latent outcome explained by the observed covariates, without treatment."""
        return self.x1 * x[:, 0] + self.x2 * x[:, 1]

    def latent_effect(self, x: np.ndarray) -> np.ndarray:
        """Treatment coefficient on the latent scale."""
        return self.base_effect + self.het_effect * x[:, 2]

    def propensity_observational(self, x: np.ndarray, s: np.ndarray) -> np.ndarray:
        if self.propensity == "constant":
            return expit(self.strength * s)
        if self.propensity == "varying":
            return expit(self.strength * expit(self.slope * x[:, 2]) * s)
        raise ValueError(f"unknown propensity: {self.propensity}")


def get_scenario(name: str, config: dict) -> Scenario:
    return Scenario(name=name, **config["scenarios"][name], **config["outcome"])


def make_rng(seed: int, label: str) -> np.random.Generator:
    """Independent, reproducible stream for (seed, label)."""
    return np.random.default_rng([int(seed), zlib.crc32(label.encode())])


def sample_covariates(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((n, 3))


def simulate(scenario: Scenario, n: int, rng: np.random.Generator, design: str) -> dict:
    """Draw n patients. design is "observational" (confounded) or "trial" (randomized)."""
    x = sample_covariates(n, rng)
    s = rng.standard_normal(n)
    eps = rng.standard_normal(n)
    if design == "observational":
        p_treat = scenario.propensity_observational(x, s)
    elif design == "trial":
        p_treat = np.full(n, 0.5)
    else:
        raise ValueError(f"unknown design: {design}")
    t = (rng.random(n) < p_treat).astype(float)
    latent = (
        scenario.severity * s
        + scenario.latent_effect(x) * t
        + scenario.prognosis(x)
        + scenario.noise_sd * eps
    )
    return {"x": x, "s": s, "t": t, "y": (latent > 0).astype(int)}


def design_matrix(x: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Model inputs in the fixed order [x1, x2, x3, t]."""
    t = np.broadcast_to(np.asarray(t, dtype=float), (len(x),))
    return np.column_stack([x, t])


def true_effect(scenario: Scenario, x: np.ndarray) -> np.ndarray:
    """tau(x) = P(y(1)=1 | x) - P(y(0)=1 | x), exact.

    s and eps are independent normals, independent of x, so severity*s + noise_sd*eps is
    N(0, severity^2 + noise_sd^2) and both potential-outcome probabilities are normal CDFs.
    """
    scale = np.hypot(scenario.severity, scenario.noise_sd)
    base = scenario.prognosis(x)
    return norm.cdf((base + scenario.latent_effect(x)) / scale) - norm.cdf(base / scale)


def true_effect_mc(
    scenario: Scenario, x: np.ndarray, rng: np.random.Generator, draws: int = 400
) -> np.ndarray:
    """Monte Carlo version of true_effect over s and the noise (common random numbers)."""
    n = len(x)
    s = rng.standard_normal((n, draws))
    eps = rng.standard_normal((n, draws))
    untreated = scenario.severity * s + scenario.noise_sd * eps + scenario.prognosis(x)[:, None]
    treated = untreated + scenario.latent_effect(x)[:, None]
    return (treated > 0).mean(axis=1) - (untreated > 0).mean(axis=1)


def true_effect_quadrature(scenario: Scenario, x_row: np.ndarray) -> float:
    """Reference for the tests: integrate over s numerically, one patient at a time."""
    x = np.asarray(x_row, dtype=float)[None, :]
    base = float(scenario.prognosis(x)[0])
    effect = float(scenario.latent_effect(x)[0])

    def integrand(s: float) -> float:
        shift = base + scenario.severity * s
        gain = norm.cdf((shift + effect) / scenario.noise_sd) - norm.cdf(shift / scenario.noise_sd)
        return gain * norm.pdf(s)

    value, _ = integrate.quad(integrand, -10, 10, epsabs=1e-11, epsrel=1e-11, limit=200)
    return value


def population_truth(scenario: Scenario, n: int, seed: int) -> dict:
    """Trial-level facts about the population: the "published" numbers and their context."""
    x = sample_covariates(n, make_rng(seed, "population"))
    tau = true_effect(scenario, x)
    high = x[:, 2] > 0
    untreated = norm.cdf(scenario.prognosis(x) / np.hypot(scenario.severity, scenario.noise_sd))
    return {
        "recovery_untreated": float(untreated.mean()),
        "recovery_treated": float((untreated + tau).mean()),
        "ate": float(tau.mean()),
        "frac_harmed": float((tau < 0).mean()),
        "effect_x3_pos": float(tau[high].mean()),
        "effect_x3_nonpos": float(tau[~high].mean()),
        "treat_all_regret": float(np.maximum(-tau, 0).mean()),
    }
