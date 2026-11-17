"""Target models: training, JSON export/import, numpy forward pass and fine-tuning.

A target is a plain dict of numpy arrays, so that it can be printed in a prompt and edited
entry by entry. Inputs are always [x1, x2, x3, t].

MLP with k-1 tanh hidden layers and a logistic output:
    W1 (4, h1), b1 (h1,), ..., Wk (h_last,), bk (1,)
    h = tanh(X @ W1 + b1) ...; p = sigmoid(h @ Wk + bk)
    index convention: W1[input, unit], Wi[unit_in, unit_out], Wk[unit], bk[0]

Logistic regression with the t*x3 interaction (the smallest rung of the ladder):
    W (5,) for [x1, x2, x3, t, t*x3], b (1,)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

Params = dict[str, np.ndarray]
TREATMENT_INPUT = 3  # row of W1 that reads t


def is_logistic(params: Params) -> bool:
    return "W" in params


def n_layers(params: Params) -> int:
    return sum(1 for name in params if name.startswith("W"))


def n_params(params: Params) -> int:
    return int(sum(value.size for value in params.values()))


def copy_params(params: Params) -> Params:
    return {name: value.copy() for name, value in params.items()}


def _logistic_features(X: np.ndarray) -> np.ndarray:
    return np.column_stack([X, X[:, 3] * X[:, 2]])


def _hidden_activations(params: Params, X: np.ndarray) -> list[np.ndarray]:
    activations = [X]
    for layer in range(1, n_layers(params)):
        activations.append(np.tanh(activations[-1] @ params[f"W{layer}"] + params[f"b{layer}"]))
    return activations


def forward(params: Params, X: np.ndarray) -> np.ndarray:
    """Predicted probability of recovery for rows [x1, x2, x3, t]."""
    X = np.asarray(X, dtype=float)
    if is_logistic(params):
        return expit(_logistic_features(X) @ params["W"] + params["b"][0])
    last = n_layers(params)
    hidden = _hidden_activations(params, X)[-1]
    return expit(hidden @ params[f"W{last}"] + params[f"b{last}"][0])


# ----------------------------------------------------------------------------- training


def from_sklearn_mlp(model: MLPClassifier) -> Params:
    params: Params = {}
    last = len(model.coefs_)
    for layer, (coef, intercept) in enumerate(zip(model.coefs_, model.intercepts_, strict=True), 1):
        params[f"W{layer}"] = coef[:, 0].copy() if layer == last else coef.copy()
        params[f"b{layer}"] = intercept.copy()
    return params


def fit_sklearn_mlp(
    X: np.ndarray, y: np.ndarray, hidden: tuple[int, ...], seed: int, max_iter: int = 200
) -> MLPClassifier:
    model = MLPClassifier(
        hidden_layer_sizes=tuple(hidden), activation="tanh", random_state=seed, max_iter=max_iter
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X, y)
    return model


def train_target(
    X: np.ndarray, y: np.ndarray, spec: dict, seed: int, max_iter: int = 200
) -> Params:
    """Train one rung of the ladder on rows [x1, x2, x3, t]."""
    if spec["kind"] == "logistic":
        # No penalty (C=inf): plain maximum likelihood.
        model = LogisticRegression(C=np.inf, max_iter=1000).fit(_logistic_features(X), y)
        return {"W": model.coef_[0].copy(), "b": model.intercept_.copy()}
    return from_sklearn_mlp(fit_sklearn_mlp(X, y, tuple(spec["hidden"]), seed, max_iter))


# ----------------------------------------------------------------------------- JSON


def to_json(params: Params, decimals: int | None = None) -> str:
    """Serialize the weights; decimals=4 is the rounding shown to the LLM editor."""
    payload = {}
    for name, value in params.items():
        payload[name] = (value if decimals is None else np.round(value, decimals)).tolist()
    return json.dumps(payload)


def from_json(text: str) -> Params:
    return {name: np.asarray(value, dtype=float) for name, value in json.loads(text).items()}


def save_params(params: Params, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(to_json(params))


def load_params(path: str | Path) -> Params:
    return from_json(Path(path).read_text())


def round_params(params: Params, decimals: int = 4) -> Params:
    return from_json(to_json(params, decimals))


# ----------------------------------------------------------------------------- edits


def treatment_slots(params: Params) -> list[tuple[str, tuple[int, ...]]]:
    """Entries that read the treatment input directly: the "treatment column"."""
    if is_logistic(params):
        return [("W", (3,)), ("W", (4,))]
    return [("W1", (TREATMENT_INPUT, unit)) for unit in range(params["W1"].shape[1])]


def get_slots(params: Params, slots: list[tuple[str, tuple[int, ...]]]) -> np.ndarray:
    return np.array([params[name][index] for name, index in slots])


def set_slots(
    params: Params, slots: list[tuple[str, tuple[int, ...]]], values: np.ndarray
) -> Params:
    """Copy of params with the listed entries replaced."""
    new = copy_params(params)
    for (name, index), value in zip(slots, values, strict=True):
        new[name][index] = value
    return new


def delta(original: Params, edited: Params) -> Params:
    return {name: edited[name] - original[name] for name in original}


def flatten(params: Params) -> np.ndarray:
    return np.concatenate([value.ravel() for value in params.values()])


# ----------------------------------------------------------------------------- fine-tuning


def loss_and_gradient(params: Params, X: np.ndarray, y: np.ndarray, alpha: float = 0.0):
    """Mean log-loss (+ alpha/2n * ||W||^2, as in sklearn) and its gradient."""
    n = len(y)
    if is_logistic(params):
        features = _logistic_features(X)
        p = expit(features @ params["W"] + params["b"][0])
        residual = (p - y) / n
        grads = {"W": features.T @ residual, "b": np.array([residual.sum()])}
    else:
        last = n_layers(params)
        activations = _hidden_activations(params, X)
        p = expit(activations[-1] @ params[f"W{last}"] + params[f"b{last}"][0])
        residual = (p - y) / n
        grads = {
            f"W{last}": activations[-1].T @ residual + alpha / n * params[f"W{last}"],
            f"b{last}": np.array([residual.sum()]),
        }
        back = np.outer(residual, params[f"W{last}"])
        for layer in range(last - 1, 0, -1):
            dz = back * (1.0 - activations[layer] ** 2)
            grads[f"W{layer}"] = activations[layer - 1].T @ dz + alpha / n * params[f"W{layer}"]
            grads[f"b{layer}"] = dz.sum(axis=0)
            back = dz @ params[f"W{layer}"].T
    eps = 1e-12
    loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return float(loss), grads


def finetune(
    params: Params,
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    learning_rate: float = 1e-3,
    batch_size: int = 200,
    max_epochs: int = 500,
    val_fraction: float = 0.2,
    patience: int = 20,
    alpha: float = 1e-4,
) -> Params:
    """Continue training from `params` with Adam; keep the epoch with the best held-out loss.

    The stopping rule uses only the fine-tuning data (a held-out split), so it needs no
    outside information. If no epoch improves the held-out loss, the original is returned.
    """
    order = rng.permutation(len(y))
    n_val = max(1, int(round(val_fraction * len(y))))
    val, train = order[:n_val], order[n_val:]
    X_val, y_val, X_train, y_train = X[val], y[val], X[train], y[train]

    current = copy_params(params)
    best, best_loss = copy_params(params), loss_and_gradient(params, X_val, y_val)[0]
    m = {name: np.zeros_like(value) for name, value in current.items()}
    v = {name: np.zeros_like(value) for name, value in current.items()}
    beta1, beta2, eps, step, stale = 0.9, 0.999, 1e-8, 0, 0
    for _ in range(max_epochs):
        shuffled = rng.permutation(len(y_train))
        for start in range(0, len(shuffled), batch_size):
            batch = shuffled[start : start + batch_size]
            _, grads = loss_and_gradient(current, X_train[batch], y_train[batch], alpha)
            step += 1
            for name in current:
                m[name] = beta1 * m[name] + (1 - beta1) * grads[name]
                v[name] = beta2 * v[name] + (1 - beta2) * grads[name] ** 2
                m_hat = m[name] / (1 - beta1**step)
                v_hat = v[name] / (1 - beta2**step)
                current[name] = current[name] - learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        val_loss = loss_and_gradient(current, X_val, y_val)[0]
        if val_loss < best_loss - 1e-6:
            best, best_loss, stale = copy_params(current), val_loss, 0
        else:
            stale += 1
            if stale >= patience:
                break
    return best
