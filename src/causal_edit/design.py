"""The experimental design: which edit attempts belong to each block (see PLAN.md)."""

from __future__ import annotations

import zlib

import numpy as np

from causal_edit.harness import EditTask

BLOCKS = ["pilot", "main", "other_condition", "manipulation", "s1", "controls", "s3", "ladder"]
MANIPULATION_SHIFTS = (-0.15, 0.15)  # stated value = true ATE + shift
MANIPULATION_FALSE = -0.20  # false value of opposite sign


def stated_values(truth: dict, level: str) -> tuple[float, ...]:
    """What the sentence states: the true effects rounded to two decimals."""
    if level == "K1":
        return ()
    if level == "K2":
        return (round(truth["ate"], 2),)
    return (round(truth["effect_x3_pos"], 2), round(truth["effect_x3_nonpos"], 2))


def manipulation_values(truth: dict) -> list[float]:
    true_ate = round(truth["ate"], 2)
    return [round(true_ate + shift, 2) for shift in MANIPULATION_SHIFTS] + [MANIPULATION_FALSE]


def _task(block, scenario, target, seed, attempt, condition, level, stated, **extra) -> EditTask:
    tag = "_".join(f"{value:+.2f}" for value in stated) or "none"
    role = extra.get("model_role", "original")
    weights = "weights" if extra.get("show_weights", True) else "noweights"
    run_id = (
        f"{block}/{scenario}/{target}/{role}/{weights}/{level}/{tag}/"
        f"{condition}/seed{seed}/try{attempt}"
    )
    return EditTask(
        run_id, block, scenario, target, seed, attempt, condition, level, stated, **extra
    )


def build_tasks(config: dict, block: str, truths: dict) -> list[EditTask]:
    """All edit attempts of one block, in the randomized order in which they are run."""
    seeds, main_target = config["seeds"], config["main_target"]
    main = config["editor"].get("main_condition")
    if block != "pilot" and main not in {"A", "B"}:
        raise ValueError("editor.main_condition is decided after the pilot and recorded in PLAN.md")
    other = "B" if main == "A" else "A"
    k2 = stated_values(truths["S2"], "K2")
    tasks: list[EditTask] = []

    def add(scenario, target, seed, attempt, condition, level, stated=None, **extra):
        stated = stated_values(truths[scenario], level) if stated is None else stated
        tasks.append(
            _task(block, scenario, target, seed, attempt, condition, level, stated, **extra)
        )

    if block == "pilot":  # S2, K2, first seed: 3 runs in A and 2 in B
        for attempt in range(3):
            add("S2", main_target, seeds[0], attempt, "A", "K2")
        for attempt in range(2):
            add("S2", main_target, seeds[0], attempt, "B", "K2")
    elif block == "main":  # S2 x {K1, K2} x main condition x 5 seeds x 3 attempts
        for level in ("K1", "K2"):
            for seed in seeds:
                for attempt in range(3):
                    add("S2", main_target, seed, attempt, main, level)
    elif block == "other_condition":  # S2 x K2 x the other condition x 5 seeds
        for seed in seeds:
            add("S2", main_target, seed, 0, other, "K2")
    elif block == "manipulation":  # three stated values that differ from the truth
        for value in manipulation_values(truths["S2"]):
            for seed in seeds:
                add("S2", main_target, seed, 0, main, "K2", stated=(value,))
    elif block == "s1":
        for seed in seeds:
            add("S1", main_target, seed, 0, main, "K1")
    elif block == "controls":  # healthy model; knowledge without weights
        for seed in seeds:
            add("S2", main_target, seed, 0, main, "K2", stated=k2, model_role="healthy")
            add("S2", main_target, seed, 0, main, "K2", stated=k2, show_weights=False)
    elif block == "s3":
        for level in ("K2", "K3"):
            for seed in seeds:
                add("S3", main_target, seed, 0, main, level)
    elif block == "ladder":
        for target in config["targets"]:
            if target != main_target:
                for seed in seeds:
                    add("S2", target, seed, 0, main, "K2")
    else:
        raise ValueError(f"unknown block: {block}")

    order = np.random.default_rng([config["editor"]["order_seed"], zlib.crc32(block.encode())])
    return [tasks[i] for i in order.permutation(len(tasks))]
