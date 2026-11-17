import pytest

from causal_edit.design import BLOCKS, build_tasks, manipulation_values

TRUTH = {"ate": 0.0849, "effect_x3_pos": 0.2997, "effect_x3_nonpos": -0.1307}
TRUTHS = {"S1": {"ate": 0.2107} | {k: 0.2107 for k in ("effect_x3_pos", "effect_x3_nonpos")},
          "S2": TRUTH, "S3": TRUTH}  # fmt: skip
EXPECTED = {"pilot": 5, "main": 30, "other_condition": 5, "manipulation": 15, "s1": 5,
            "controls": 10, "s3": 10, "ladder": 20}  # fmt: skip


def with_main(config, condition):
    return config | {"editor": config["editor"] | {"main_condition": condition}}


def test_call_counts_match_the_plan(config):
    cfg = with_main(config, "A")
    counts = {block: len(build_tasks(cfg, block, TRUTHS)) for block in BLOCKS}
    assert counts == EXPECTED and sum(counts.values()) == 100


def test_run_ids_are_unique_and_order_is_reproducible(config):
    cfg = with_main(config, "A")
    tasks = [task for block in BLOCKS for task in build_tasks(cfg, block, TRUTHS)]
    assert len({task.run_id for task in tasks}) == len(tasks)
    first = [task.run_id for task in build_tasks(cfg, "main", TRUTHS)]
    assert first == [task.run_id for task in build_tasks(cfg, "main", TRUTHS)]
    assert first != sorted(first)  # randomized, not grouped


def test_pilot_needs_no_decision_but_other_blocks_do(config):
    cfg = with_main(config, None)
    conditions = sorted(task.condition for task in build_tasks(cfg, "pilot", TRUTHS))
    assert conditions == ["A", "A", "A", "B", "B"]
    with pytest.raises(ValueError):
        build_tasks(cfg, "main", TRUTHS)


def test_main_condition_switch(config):
    b_main = build_tasks(with_main(config, "B"), "main", TRUTHS)
    assert {task.condition for task in b_main} == {"B"}
    other = build_tasks(with_main(config, "B"), "other_condition", TRUTHS)
    assert {task.condition for task in other} == {"A"}


def test_manipulation_values_stay_away_from_the_original_model():
    values = manipulation_values(TRUTH)
    assert values == [-0.07, 0.23, -0.20]
    assert all(abs(value - (-0.354)) >= 0.15 for value in values)


def test_controls(config):
    tasks = build_tasks(with_main(config, "A"), "controls", TRUTHS)
    assert sum(task.model_role == "healthy" for task in tasks) == 5
    assert sum(not task.show_weights for task in tasks) == 5
    assert {task.stated for task in tasks} == {(0.08,)}
