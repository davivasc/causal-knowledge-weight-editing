"""Common figure style and the project figures.

Every figure is drawn from the CSV files in results/, so figures can be regenerated
without rerunning anything. Colours follow the Okabe-Ito palette and each method keeps
the same colour in every figure. Text is always ink; identity is carried by the mark.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

# Okabe-Ito palette; one fixed colour per method.
COLORS = {
    "B1": "#D55E00",  # observational training (B0 is B1 at n = 100,000)
    "B0": "#D55E00",
    "B2": "#F0E442",
    "B3": "#0072B2",
    "B4": "#009E73",
    "B5": "#6B6B6B",
    "B6": "#E69F00",
    "B7": "#56B4E9",
    "B8": "#CC79A7",
    "LLM": "#000000",
    "treat_all": "#6B6B6B",
}
INK = "#1A1A1A"
MUTED = "#4A4A4A"
SURFACE = "#FFFFFF"


def set_style() -> None:
    """Apply the shared matplotlib style (same as the companion project)."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8A8A8A",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def save_figure(fig: Figure, directory: str | Path, name: str) -> None:
    """Write a figure as PNG (300 dpi) and PDF."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", bbox_inches="tight")
    # No creation date, so that rerunning the pipeline leaves the file unchanged.
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})


def load_summary(results: str | Path) -> pd.DataFrame:
    summary = pd.read_csv(Path(results) / "baseline_summary.csv")
    summary["knowledge"] = summary["knowledge"].fillna("")
    return summary


def pick(summary, scenario, method, knowledge="", n=None, target="mlp16") -> pd.Series:
    """The single summary row of one method."""
    rows = summary[
        (summary["scenario"] == scenario)
        & (summary["target"] == target)
        & (summary["method"] == method)
        & (summary["knowledge"] == knowledge)
    ]
    if n is not None:
        rows = rows[rows["n"] == n]
    if len(rows) != 1:
        raise KeyError(f"{len(rows)} rows for {scenario}/{target}/{method}/{knowledge}/{n}")
    return rows.iloc[0]


def _count(n: float) -> str:
    return f"{int(n):,}"


def _spread_labels(values: list[float], gap: float, low: float, high: float) -> list[float]:
    """Label heights as close as possible to their values, at least `gap` apart."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(placed)):
            overlap = gap - (placed[i] - placed[i - 1])
            if overlap > 1e-12:
                placed[i - 1] -= overlap / 2
                placed[i] += overlap / 2
                moved = True
        shift = max(0.0, low - placed[0]) - max(0.0, placed[-1] - high)
        placed += shift
        if not moved:
            break
    out = np.empty(len(values))
    out[order] = placed
    return list(out)


def _merge_ties(items: list[tuple[float, str]], tolerance: float) -> list[tuple[float, str]]:
    """Marks that sit on top of each other share one label."""
    merged: list[tuple[float, list[str]]] = []
    for y, text in sorted(items):
        if merged and abs(y - merged[-1][0]) <= tolerance:
            merged[-1][1].append(text)
        else:
            merged.append((y, [text]))
    return [(y, textwrap.fill(", ".join(texts), 30)) for y, texts in merged]


def _gutter_labels(ax, items: list[tuple[float, str]], x_anchor: float, fmt) -> None:
    """Direct labels in the right margin, joined to their marks by a hairline."""
    low, high = ax.get_ylim()
    items = _merge_ties(items, 0.01 * (high - low))
    gaps = [0.075 * (high - low) * (1 + 0.6 * text.count("\n")) for _, text in items]
    heights = _spread_labels([y for y, _ in items], max(gaps), low, high)
    for (y, text), height in zip(items, heights, strict=True):
        ax.annotate(
            f"{text}: {fmt(y)}",
            xy=(x_anchor, y),
            xytext=(1.06, height),
            textcoords=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=9,
            color=INK,
            arrowprops={
                "arrowstyle": "-",
                "color": "#9A9A9A",
                "lw": 0.6,
                "shrinkA": 1,
                "shrinkB": 5,
            },
            annotation_clip=False,
        )


def _pick_llm(
    llm_summary: pd.DataFrame | None,
    block: str,
    scenario: str,
    knowledge: str,
    target: str = "mlp16",
    subset: str = "all",
) -> pd.Series | None:
    if llm_summary is None or llm_summary.empty:
        return None
    rows = llm_summary[
        (llm_summary["block"] == block)
        & (llm_summary["scenario"] == scenario)
        & (llm_summary["target"] == target)
        & (llm_summary["knowledge_level"] == knowledge)
        & (llm_summary["model_role"] == "original")
        & (llm_summary["show_weights"])
        & (llm_summary["subset"] == subset)
    ]
    return rows.iloc[0] if len(rows) else None


def draw_more_data_panel(
    ax,
    summary: pd.DataFrame,
    scenario: str,
    metric: str,
    fmt,
    scale: float = 1.0,
    llm_summary: pd.DataFrame | None = None,
):
    """One F1 panel: the flat B1 line against n, and the fixes at n = 100,000."""
    b1 = summary[
        (summary["scenario"] == scenario)
        & (summary["method"] == "B1")
        & (summary["target"] == "mlp16")
    ].sort_values("n")
    ax.errorbar(
        b1["n"],
        b1[f"{metric}_mean"] * scale,
        yerr=b1[f"{metric}_std"] * scale,
        color=COLORS["B1"],
        lw=2,
        marker="o",
        ms=8,
        mec=SURFACE,
        mew=1.5,
        capsize=3,
        zorder=3,
    )
    n_max = float(b1["n"].max())
    treat_all = pick(summary, scenario, "treat_all")[f"{metric}_mean"] * scale
    ax.axhline(treat_all, color=COLORS["treat_all"], lw=1.0, zorder=1)

    items = [
        (float(b1[f"{metric}_mean"].iloc[-1]) * scale, "Observational only (B1)"),
        (treat_all, "Treat everyone"),
    ]
    fixes = [
        ("B7", "K2", "Output shift (B7)", "s"),
        ("B3", "K2", "Weight edit (B3)", "D"),
        ("B4", "", "Trial-trained (B4)", "^"),
    ]
    for method, knowledge, text, marker in fixes:
        row = pick(summary, scenario, method, knowledge)
        value = row[f"{metric}_mean"] * scale
        ax.errorbar(
            [n_max],
            [value],
            yerr=[row[f"{metric}_std"] * scale],
            color=COLORS[method],
            marker=marker,
            ms=8,
            mec=SURFACE,
            mew=1.5,
            capsize=3,
            lw=1.5,
            zorder=4,
        )
        items.append((value, text))

    llm_row = _pick_llm(
        llm_summary,
        "main" if scenario == "S2" else "s1",
        scenario,
        "K2" if scenario == "S2" else "K1",
    )
    if llm_row is not None and pd.notna(llm_row.get(f"{metric}_mean")):
        val = float(llm_row[f"{metric}_mean"]) * scale
        err = float(llm_row.get(f"{metric}_std", 0.0) or 0.0) * scale
        ax.errorbar(
            [n_max],
            [val],
            yerr=[err],
            color=COLORS["LLM"],
            marker="P",
            ms=9,
            mec=SURFACE,
            mew=1.5,
            capsize=3,
            lw=1.5,
            zorder=5,
        )
        items.append((val, f"LLM edit ({llm_row['condition']})"))

    ax.set_xscale("log")
    ax.set_xticks(list(b1["n"]))
    ax.set_xticklabels([_count(n) for n in b1["n"]])
    ax.minorticks_off()
    ax.set_xlim(b1["n"].min() / 1.6, n_max * 1.6)
    ax.set_xlabel("Observational patients used for training")
    top = float(((b1[f"{metric}_mean"] + b1[f"{metric}_std"]) * scale).max())
    ax.set_ylim(-0.04 * top, 1.08 * top)
    _gutter_labels(ax, items, n_max, fmt)


def figure_f1(summary: pd.DataFrame, llm_summary: pd.DataFrame | None = None) -> Figure:
    """F1: more observational data does not fix the model; one published number nearly does."""
    set_style()
    # Each panel is followed by an empty column that holds its direct labels.
    fig, grid = plt.subplots(1, 4, figsize=(13.6, 4.0), width_ratios=[1, 0.9, 1, 0.9])
    fig.subplots_adjust(wspace=0.12, top=0.80)
    axes = [grid[0], grid[2]]
    for gutter in (grid[1], grid[3]):
        gutter.axis("off")
    s2 = pick(summary, "S2", "B1", n=100_000)
    treat = pick(summary, "S2", "treat_all")
    draw_more_data_panel(axes[0], summary, "S2", "regret", lambda v: f"{v:.3f}", 1.0, llm_summary)
    axes[0].set_ylabel("Regret (lost probability of recovery)")
    axes[0].set_title(
        "A. Heterogeneous effect (S2): with 100 times more data,\n"
        f"regret stops at {s2['regret_mean']:.3f}, above treating everyone "
        f"({treat['regret_mean']:.3f})",
        loc="left",
    )
    s1 = pick(summary, "S1", "B1", n=100_000)
    draw_more_data_panel(
        axes[1], summary, "S1", "wrong_rate", lambda v: f"{v:.0f}%", 100, llm_summary
    )
    axes[1].set_ylabel("Wrong recommendations (% of patients)")
    axes[1].set_title(
        f"B. Treatment helps everyone (S1): {100 * s1['wrong_rate_mean']:.0f}% of the\n"
        "recommendations are wrong at every sample size",
        loc="left",
    )
    fig.suptitle(
        "More observational data does not fix a confounded model; "
        "one published trial result nearly does",
        x=0.125,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    return fig


def figure_f5(summary: pd.DataFrame, llm_summary: pd.DataFrame | None = None) -> Figure:
    """F5: how many individual trial patients is one sentence of knowledge worth?"""
    set_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    fig.subplots_adjust(right=0.62, top=0.84)
    b8 = summary[
        (summary["scenario"] == "S2") & (summary["method"] == "B8") & (summary["target"] == "mlp16")
    ].sort_values("n")
    ax.errorbar(
        b8["n"],
        b8["regret_mean"],
        yerr=b8["regret_std"],
        color=COLORS["B8"],
        lw=2,
        marker="o",
        ms=8,
        mec=SURFACE,
        mew=1.5,
        capsize=3,
        zorder=3,
    )
    n_max = float(b8["n"].max())
    items = [
        (float(b8["regret_mean"].iloc[-1]), f"Fine-tune on {_count(n_max)} trial patients (B8)")
    ]
    for method, text in [
        ("B3", "Weight edit, published average (B3)"),
        ("B7", "Output shift, published average (B7)"),
    ]:
        value = float(pick(summary, "S2", method, "K2")["regret_mean"])
        ax.axhline(value, color=COLORS[method], lw=2, zorder=2)
        items.append((value, text))
    llm_row = _pick_llm(llm_summary, "main", "S2", "K2")
    if llm_row is not None and pd.notna(llm_row.get("regret_mean")):
        llm_val = float(llm_row["regret_mean"])
        ax.axhline(llm_val, color=COLORS["LLM"], lw=2, ls="--", zorder=2)
        items.append((llm_val, f"LLM edit ({llm_row['condition']})"))
    ax.set_xscale("log")
    ax.set_xticks(list(b8["n"]))
    ax.set_xticklabels([_count(n) for n in b8["n"]])
    ax.minorticks_off()
    ax.set_xlim(b8["n"].min() / 1.5, n_max * 1.5)
    top = float((b8["regret_mean"] + b8["regret_std"]).max())
    ax.set_ylim(-0.04 * top, 1.1 * top)
    ax.set_xlabel("Randomized patients used for fine-tuning")
    ax.set_ylabel("Regret in S2")
    _gutter_labels(ax, items, n_max, lambda v: f"{v:.3f}")

    b3 = float(pick(summary, "S2", "B3", "K2")["regret_mean"])
    below = b8[b8["regret_mean"] <= b3]["n"]
    above = b8[b8["regret_mean"] > b3]["n"]
    if len(below) and len(above) and above.max() < below.min():
        claim = f"between {_count(above.max())} and {_count(below.min())}"
    elif len(below):
        claim = f"fewer than {_count(below.min())}"
    else:
        claim = f"more than {_count(n_max)}"
    ax.set_title(
        "One sentence with the published average effect is worth\n"
        f"{claim} individual trial patients",
        loc="left",
        fontweight="bold",
    )
    return fig


def figure_f2(summary: pd.DataFrame, manip: dict) -> Figure:
    """F2: Manipulation test (implied ATE and policy regret across stated ATE values)."""
    set_style()
    per_seed = manip["per_seed"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    fig.subplots_adjust(wspace=0.28, top=0.80)

    # Panel A: Implied ATE vs Stated ATE.
    ax = axes[0]
    b0_ate = float(pick(summary, "S2", "B0")["ate_implied_mean"])
    ax.axhline(b0_ate, color=COLORS["B0"], lw=1.2, ls=":", label=f"Original B0 ({b0_ate:+.2f})")
    xs = sorted(per_seed["stated"].unique())
    grid_x = np.linspace(min(xs) - 0.03, max(xs) + 0.03, 50)
    ax.plot(grid_x, grid_x, color=MUTED, lw=1.0, ls="--", label="Identity (implied = stated)")

    for stated_val, grp in per_seed.groupby("stated"):
        is_false = np.isclose(stated_val, -0.20)
        color = "#D55E00" if is_false else COLORS["LLM"]
        ax.scatter(
            [stated_val] * len(grp),
            grp["ate_implied"],
            color=color,
            alpha=0.45,
            s=28,
            zorder=3,
        )
        mean_y = float(grp["ate_implied"].mean())
        std_y = float(grp["ate_implied"].std(ddof=1)) if len(grp) > 1 else 0.0
        ax.errorbar(
            [stated_val],
            [mean_y],
            yerr=[std_y],
            color=color,
            marker="D" if is_false else "o",
            ms=8,
            mec=SURFACE,
            mew=1.5,
            capsize=3,
            lw=1.8,
            zorder=4,
        )
    agg_ate = per_seed.groupby("stated")["ate_implied"].mean().reset_index()
    ax.plot(agg_ate["stated"], agg_ate["ate_implied"], color=COLORS["LLM"], lw=1.5, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:+.2f}\n(false)" if np.isclose(x, -0.20) else f"{x:+.2f}" for x in xs])
    ax.set_xlabel("Stated average effect in prompt")
    ax.set_ylabel("Implied average effect after edit")
    if "false_moved_toward_seeds" in manip:
        false_line = (
            f"with false -0.20 stated, the edit moves toward it in "
            f"{manip['false_moved_toward_seeds']}/{manip['n_false_seeds']} seeds"
        )
    else:
        false_line = (
            f"closer to false -0.20 than to the truth in "
            f"{manip['false_followed_seeds']}/{manip['n_false_seeds']} seeds"
        )
    ax.set_title(
        f"A. Implied ATE against stated value (slope = {manip['slope']:.2f});\n{false_line}",
        loc="left",
    )
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel B: Policy regret across stated values.
    ax2 = axes[1]
    b0_reg = float(pick(summary, "S2", "B0")["regret_mean"])
    treat_reg = float(pick(summary, "S2", "treat_all")["regret_mean"])
    b3_reg = float(pick(summary, "S2", "B3", "K2")["regret_mean"])
    ax2.axhline(b0_reg, color=COLORS["B0"], lw=1.2, ls=":", label=f"Original B0 ({b0_reg:.3f})")
    ax2.axhline(
        treat_reg, color=COLORS["treat_all"], lw=1.0, ls="--", label=f"Treat all ({treat_reg:.3f})"
    )
    ax2.axhline(b3_reg, color=COLORS["B3"], lw=1.2, ls="-.", label=f"B3 at truth ({b3_reg:.3f})")
    for stated_val, grp in per_seed.groupby("stated"):
        is_false = np.isclose(stated_val, -0.20)
        color = "#D55E00" if is_false else COLORS["LLM"]
        mean_r = float(grp["regret"].mean())
        std_r = float(grp["regret"].std(ddof=1)) if len(grp) > 1 else 0.0
        ax2.errorbar(
            [stated_val],
            [mean_r],
            yerr=[std_r],
            color=color,
            marker="D" if is_false else "o",
            ms=8,
            mec=SURFACE,
            mew=1.5,
            capsize=3,
            lw=1.8,
            zorder=4,
        )
    agg_reg = per_seed.groupby("stated")["regret"].mean().reset_index()
    ax2.plot(agg_reg["stated"], agg_reg["regret"], color=COLORS["LLM"], lw=1.5, zorder=3)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{x:+.2f}\n(false)" if np.isclose(x, -0.20) else f"{x:+.2f}" for x in xs])
    ax2.set_xlabel("Stated average effect in prompt")
    ax2.set_ylabel("Policy regret in S2")
    best = float(agg_reg.loc[agg_reg["regret"].idxmin(), "stated"])
    ax2.set_title(
        f"B. Mean regret is lowest when {best:+.2f} is stated\n(true effect is +0.08)",
        loc="left",
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.5)
    headline = (
        f"The edited model's effect moves with the stated number, true or false "
        f"(slope {manip['slope']:.2f})"
        if manip["slope"] >= 0.5
        else "Manipulation test: the edited model's effect does not follow the stated number "
        f"(slope {manip['slope']:.2f})"
    )
    fig.suptitle(
        headline,
        x=0.125,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    return fig


def figure_f3(summary: pd.DataFrame, llm_summary: pd.DataFrame) -> Figure:
    """F3: Knowledge granularity (regret by knowledge level K1, K2, K3 for LLM vs B3)."""
    set_style()
    has_s3 = _pick_llm(llm_summary, "s3", "S3", "K2") is not None
    ncols = 2 if has_s3 else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5.8 * ncols, 4.0), squeeze=False)
    fig.subplots_adjust(wspace=0.28, top=0.80)

    panels = [("S2", "main", ["K1", "K2"], "A. Constant bias (S2)")]
    if has_s3:
        panels.append(("S3", "s3", ["K2", "K3"], "B. Varying bias (S3)"))
    verdicts = []

    for ax, (scenario, block, levels, title) in zip(axes[0], panels, strict=True):
        b0 = float(pick(summary, scenario, "B0")["regret_mean"])
        b6 = float(pick(summary, scenario, "B6")["regret_mean"])
        treat = float(pick(summary, scenario, "treat_all")["regret_mean"])
        ax.axhline(b0, color=COLORS["B0"], lw=1.2, ls=":", label=f"Original B0 ({b0:.3f})")
        ax.axhline(
            treat, color=COLORS["treat_all"], lw=1.0, ls="--", label=f"Treat all ({treat:.3f})"
        )
        ax.axhline(b6, color=COLORS["B6"], lw=1.2, ls="-.", label=f"Sign flip B6 ({b6:.3f})")

        xs = np.arange(len(levels), dtype=float)
        b3_means = [float(pick(summary, scenario, "B3", lv)["regret_mean"]) for lv in levels]
        b3_stds = [float(pick(summary, scenario, "B3", lv)["regret_std"]) for lv in levels]
        ax.errorbar(
            xs - 0.08,
            b3_means,
            yerr=b3_stds,
            color=COLORS["B3"],
            marker="D",
            ms=8,
            mec=SURFACE,
            mew=1.5,
            capsize=3,
            lw=1.5,
            label="Numerical opt. (B3)",
            zorder=4,
        )
        llm_means, llm_stds, valid_xs = [], [], []
        for idx, lv in enumerate(levels):
            row = _pick_llm(llm_summary, block, scenario, lv)
            if row is not None and pd.notna(row.get("regret_mean")):
                valid_xs.append(xs[idx] + 0.08)
                llm_means.append(float(row["regret_mean"]))
                llm_stds.append(float(row.get("regret_std", 0.0) or 0.0))
        if valid_xs:
            low_err = [min(m, s) for m, s in zip(llm_means, llm_stds, strict=True)]
            ax.errorbar(
                valid_xs,
                llm_means,
                yerr=[low_err, llm_stds],
                color=COLORS["LLM"],
                marker="P",
                ms=9,
                mec=SURFACE,
                mew=1.5,
                capsize=3,
                lw=1.5,
                label="LLM edit",
                zorder=5,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(levels)
        ax.set_xlim(-0.5, len(levels) - 0.5)
        top = max([b0, b6] + [m + s for m, s in zip(llm_means, llm_stds, strict=True)])
        ax.set_ylim(-0.004, top * 1.10)
        ax.set_xlabel("Knowledge level")
        ax.set_ylabel("Policy regret")
        if len(llm_means) == len(levels):
            coarse, fine = llm_means
            title += f": LLM regret {coarse:.3f} with {levels[0]}, {fine:.3f} with {levels[1]}"
            # "Helps" only if the finer level cuts the mean regret by at least a fifth.
            helps = fine < 0.8 * coarse
            verdicts.append(
                f"{levels[1]} {'lowers' if helps else 'does not lower'} mean LLM regret "
                f"against {levels[0]} in {scenario}"
            )
        ax.set_title(title, loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8.5)

    fig.suptitle(
        "; ".join(verdicts) or "Policy regret by granularity of external causal knowledge",
        x=0.125,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    return fig


def _delta_matrix(original: dict, edited: dict) -> tuple[np.ndarray, float]:
    """6x16 matrix of weight deltas for mlp16: [W1[0..3], b1, W2], plus scalar delta of b2."""
    d_w1 = edited["W1"] - original["W1"]  # (4, 16)
    d_b1 = (edited["b1"] - original["b1"]).reshape(1, -1)  # (1, 16)
    d_w2 = (edited["W2"] - original["W2"]).reshape(1, -1)  # (1, 16)
    d_b2 = float((edited["b2"] - original["b2"])[0])
    return np.vstack([d_w1, d_b1, d_w2]), d_b2


def figure_f4(
    original: dict,
    llm_edited: dict,
    b3_edited: dict,
    b6_edited: dict,
    explanation: str = "",
) -> Figure:
    """F4: Diagnostic heatmap of weight changes Δ across layers for LLM, B3 and B6."""
    set_style()
    mats = [
        ("LLM edit", *_delta_matrix(original, llm_edited)),
        ("Numerical opt. (B3)", *_delta_matrix(original, b3_edited)),
        ("Sign flip (B6)", *_delta_matrix(original, b6_edited)),
    ]
    vmax = max(max(float(np.abs(m).max()), abs(db2), 1e-3) for _, m, db2 in mats)
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 6.2), sharex=True)
    fig.subplots_adjust(hspace=0.35, top=0.88, bottom=0.18, right=0.88)
    row_labels = ["W1[0] (x1)", "W1[1] (x2)", "W1[2] (x3)", "W1[3] (t)", "b1", "W2"]

    im = None
    for ax, (title, mat, db2) in zip(axes, mats, strict=True):
        ax.grid(False)
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=8.5)
        ax.set_title(f"{title} (Δb2 = {db2:+.3f})", loc="left", fontsize=10)
    axes[-1].set_xticks(range(mat.shape[1]))
    axes[-1].set_xticklabels([str(i) for i in range(mat.shape[1])], fontsize=8.5)
    axes[-1].set_xlabel("Hidden unit index (0 to 15)")

    cax = fig.add_axes([0.90, 0.20, 0.018, 0.66])
    fig.colorbar(im, cax=cax, label="Δ weight (edited − original)")
    fig.suptitle(
        "Weight changes (Δ) across layers: LLM edit alongside B3 and the sign-flip shortcut B6",
        x=0.125,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )
    if explanation:
        short = textwrap.shorten(explanation.replace("\n", " "), width=260, placeholder="...")
        wrapped = textwrap.fill(f'LLM explanation: "{short}"', width=135)
        fig.text(
            0.125,
            0.02,
            wrapped,
            ha="left",
            va="bottom",
            fontsize=8.8,
            color=MUTED,
        )
    return fig


def figure_f6(summary: pd.DataFrame, llm_summary: pd.DataFrame) -> Figure:
    """F6: Ladder of targets (regret in S2 with K2 against target parameter count)."""
    set_style()
    sizes = [
        ("logistic", 6),
        ("mlp16", 97),
        ("mlp16x16", 369),
        ("mlp32x32", 1249),
        ("mlp64x64", 4545),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    fig.subplots_adjust(top=0.82)

    xs = [s for _, s in sizes]
    for method, knowledge, label, marker in [
        ("B0", "", "Original observational (B0)", "o"),
        ("B7", "K2", "Output shift (B7)", "s"),
        ("B3", "K2", "Numerical weight edit (B3)", "D"),
    ]:
        ys = [
            float(pick(summary, "S2", method, knowledge, target=t)["regret_mean"]) for t, _ in sizes
        ]
        errs = [
            float(pick(summary, "S2", method, knowledge, target=t)["regret_std"]) for t, _ in sizes
        ]
        ax.errorbar(
            xs,
            ys,
            yerr=errs,
            color=COLORS[method],
            marker=marker,
            ms=7,
            mec=SURFACE,
            mew=1.3,
            capsize=3,
            lw=1.8,
            label=label,
            zorder=3,
        )
    treat = float(pick(summary, "S2", "treat_all")["regret_mean"])
    ax.axhline(treat, color=COLORS["treat_all"], lw=1.0, ls="--", label="Treat everyone")

    llm_xs, llm_ys, llm_errs = [], [], []
    for t, s in sizes:
        block = "main" if t == "mlp16" else "ladder"
        row = _pick_llm(llm_summary, block, "S2", "K2", target=t)
        if row is not None and pd.notna(row.get("regret_mean")):
            llm_xs.append(s)
            llm_ys.append(float(row["regret_mean"]))
            llm_errs.append(float(row.get("regret_std", 0.0) or 0.0))
    if llm_xs:
        ax.errorbar(
            llm_xs,
            llm_ys,
            yerr=llm_errs,
            color=COLORS["LLM"],
            marker="P",
            ms=8,
            mec=SURFACE,
            mew=1.3,
            capsize=3,
            lw=2.0,
            label="LLM edit (K2)",
            zorder=5,
        )
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{t}\n({s:,})" for t, s in sizes], fontsize=8.5)
    ax.minorticks_off()
    ax.set_xlabel("Target architecture (number of parameters)")
    ax.set_ylabel("Policy regret in S2")
    deep = [y for x, y in zip(llm_xs, llm_ys, strict=True) if x > 97]
    if deep and min(deep) >= 0.8 * treat:
        headline = (
            'On two-layer targets the LLM edit is no better than "treat everyone";\n'
            "numerical optimization (B3) and the output shift (B7) do not degrade"
        )
    elif deep:
        headline = "Target ladder: LLM, B3 and B7 regret from 6 to 4,545 parameters"
    else:
        headline = "Target ladder: B3 and B7 regret from 6 to 4,545 parameters"
    ax.set_title(headline, loc="left", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8.5)
    return fig


def figure_f7(summary: pd.DataFrame, llm_summary: pd.DataFrame) -> Figure:
    """F7: S2 (constant bias) vs S3 (varying bias) across B7, B3 and LLM with K2 and K3."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    fig.subplots_adjust(wspace=0.18, top=0.80)

    specs = [
        (
            "S2",
            "main",
            "A. Constant confounding bias (S2)",
            [("B7", "K2"), ("B7", "K3"), ("B3", "K2"), ("B3", "K3"), ("LLM", "K2")],
        ),
        (
            "S3",
            "s3",
            "B. Varying confounding bias across x3 (S3)",
            [("B7", "K2"), ("B7", "K3"), ("B3", "K2"), ("B3", "K3"), ("LLM", "K2"), ("LLM", "K3")],
        ),
    ]

    for ax, (scenario, llm_block, title, categories) in zip(axes, specs, strict=True):
        b0 = float(pick(summary, scenario, "B0")["regret_mean"])
        treat = float(pick(summary, scenario, "treat_all")["regret_mean"])
        ax.axhline(b0, color=COLORS["B0"], lw=1.2, ls=":", label=f"Original B0 ({b0:.3f})")
        ax.axhline(
            treat, color=COLORS["treat_all"], lw=1.0, ls="--", label=f"Treat all ({treat:.3f})"
        )
        for idx, (method, lv) in enumerate(categories):
            if method == "LLM":
                blk = "main" if (scenario == "S2" and lv == "K2") else llm_block
                row = _pick_llm(llm_summary, blk, scenario, lv)
                if row is None or pd.isna(row.get("regret_mean")):
                    continue
                val, err = float(row["regret_mean"]), float(row.get("regret_std", 0.0) or 0.0)
                marker = "P"
            else:
                row = pick(summary, scenario, method, lv)
                val, err = float(row["regret_mean"]), float(row["regret_std"])
                marker = "s" if method == "B7" else "D"
            ax.errorbar(
                [idx],
                [val],
                yerr=[[min(val, err)], [err]],
                color=COLORS[method],
                marker=marker,
                ms=8,
                mec=SURFACE,
                mew=1.5,
                capsize=3,
                lw=1.8,
                zorder=4,
            )
        ax.set_xticks(range(len(categories)))
        ax.set_xticklabels([f"{m}\n({lv})" for m, lv in categories], fontsize=8.5)
        ax.set_xlim(-0.6, len(categories) - 0.4)
        ax.set_ylim(-0.004, 0.148)
        ax.set_title(title, loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    axes[0].set_ylabel("Policy regret")
    shift_s2 = float(pick(summary, "S2", "B7", "K2")["regret_mean"])
    shift_s3 = float(pick(summary, "S3", "B7", "K2")["regret_mean"])
    b3_k3 = float(pick(summary, "S3", "B3", "K3")["regret_mean"])
    fig.suptitle(
        f"When bias varies (S3) the average-effect shift B7 goes from {shift_s2:.3f} to "
        f"{shift_s3:.3f}; subgroup knowledge brings B3 to {b3_k3:.3f}",
        x=0.125,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )
    return fig


def figure_one_pager(
    summary: pd.DataFrame,
    sentences: list[str],
    llm_summary: pd.DataFrame | None = None,
) -> Figure:
    """F1 with a three-sentence caption underneath."""
    fig = figure_f1(summary, llm_summary)
    caption = "\n".join(textwrap.fill(sentence, 150) for sentence in sentences)
    fig.text(0.125, -0.04, caption, ha="left", va="top", fontsize=10, color=INK, linespacing=1.5)
    return fig
