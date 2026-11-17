"""Injecting causal knowledge into a confounded model by editing its weights."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Read config.yaml (the single source of truth for seeds, coefficients and budgets)."""
    with open(path or ROOT / "config.yaml") as handle:
        return yaml.safe_load(handle)
