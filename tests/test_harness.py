import json

import numpy as np
import pytest

from causal_edit.baselines import b6_sign_flip
from causal_edit.editors import MockEditor
from causal_edit.harness import (
    API_KEY_ENV,
    STATUS_API_ERROR,
    STATUS_BUDGET,
    STATUS_INVALID,
    STATUS_OK,
    STATUS_OUTPUT_LIMIT,
    STATUS_SAFETY,
    STATUS_TIMEOUT,
    Budget,
    BudgetExceeded,
    CallLog,
    EditorSettings,
    EditTask,
    EditValidationError,
    apply_edits,
    build_prompt,
    implied_summary,
    knowledge_text,
    parse_response,
    read_logs,
    run_edit,
)
from causal_edit.metrics import implied_effect
from causal_edit.target import from_json, round_params

SETTINGS = EditorSettings(
    max_output_tokens=1000,
    time_limit_seconds=10,
    price_input_per_mtok=4.0,
    price_output_per_mtok=20.0,
    max_evaluations=10,
)


def answer(edits):
    return json.dumps({"edits": edits, "explanation": "test"})


def task(condition="A", **extra):
    return EditTask("test/run", "test", "S2", "mlp16", 0, 0, condition, "K2", (0.08,), **extra)


@pytest.fixture
def x_sample(obs_data):
    return obs_data["x"][:1000]


def run(params, x_sample, tmp_path, mode="empty", condition="A", budget=None, **kwargs):
    log = CallLog(tmp_path / "calls.jsonl")
    editor = MockEditor(mode, **kwargs)
    budget = budget or Budget(max_calls=100, max_usd=100.0)
    record = run_edit(task(condition), params, x_sample, editor, budget, log, SETTINGS)
    return record, editor, budget, log


# ------------------------------------------------------------------ parsing and applying


def test_empty_edit_list_returns_the_original_weights(params):
    edited = apply_edits(params, parse_response(answer([]), params))
    for name in params:
        np.testing.assert_array_equal(edited[name], params[name])
        assert edited[name] is not params[name]


def test_valid_answer_inside_a_code_fence(params):
    text = "Here:\n```json\n" + answer([{"param": "b1", "index": [5], "value": -0.0871}]) + "\n```"
    edited = apply_edits(params, parse_response(text, params))
    assert edited["b1"][5] == -0.0871


@pytest.mark.parametrize(
    "edit",
    [
        {"param": "W9", "index": [0, 0], "value": 0.1},  # unknown parameter
        {"param": "W1", "index": [4, 0], "value": 0.1},  # row outside the shape
        {"param": "W1", "index": [0, 16], "value": 0.1},  # column outside the shape
        {"param": "W1", "index": [3], "value": 0.1},  # wrong number of indices
        {"param": "W1", "index": [0, -1], "value": 0.1},  # negative index
        {"param": "b1", "index": [1.5], "value": 0.1},  # non-integer index
        {"param": "b2", "index": [0], "value": 100.0},  # too large
        {"param": "b2", "index": [0], "value": -1e5},  # far too large
        {"param": "b2", "index": [0], "value": "0.1"},  # not a number
        {"param": "b2", "index": [0]},  # no value
    ],
)
def test_parser_rejects_bad_edits(params, edit):
    with pytest.raises(EditValidationError):
        parse_response(answer([edit]), params)


@pytest.mark.parametrize(
    "text",
    [
        "I would rather not edit this model.",
        '{"edits": [{"param": "b2", "index": [0], "value": NaN}]}',
        '{"edits": [{"param": "b2", "index": [0], "value": Infinity}]}',
        '{"edits": "none"}',
        '{"edits": [',
    ],
)
def test_parser_rejects_bad_answers(params, text):
    with pytest.raises(EditValidationError):
        parse_response(text, params)


def test_parser_rejects_more_edits_than_parameters(params):
    edits = [{"param": "b2", "index": [0], "value": 0.1}] * 98
    with pytest.raises(EditValidationError):
        parse_response(answer(edits), params)


# ------------------------------------------------------------------ prompt


def test_prompt_weights_round_trip(params, x_sample):
    prompt = build_prompt(params, x_sample, knowledge_text("K2", "S2", (0.08,)), "A")
    shown = from_json(prompt.split("```json\n")[1].split("\n```")[0])
    rounded = round_params(params, 4)
    for name in params:
        np.testing.assert_array_equal(shown[name], rounded[name])


def test_prompt_says_what_it_must_and_nothing_else(params, x_sample):
    stated = knowledge_text("K2", "S2", (-0.20,))  # a false value: the truth must not leak
    prompt = build_prompt(params, x_sample, stated, "A").lower()
    for required in ("not randomized", "feature_3", "treatment", "-0.20", "tanh", "no tools"):
        assert required in prompt
    for forbidden in ("severity", "confound", "unmeasured", "hidden variable", "+0.08", "0.085",
                      "treatment column", "sign", "drug", "hiv", "actg"):  # fmt: skip
        assert forbidden not in prompt
    assert "evaluate" not in prompt
    assert "evaluate" in build_prompt(params, x_sample, stated, "B")


def test_prompt_without_weights_hides_every_value(params, x_sample):
    prompt = build_prompt(params, x_sample, knowledge_text("K2", "S2", (0.08,)), "A", False)
    assert "```json" not in prompt and "not available" in prompt
    assert f"{params['W1'][3, 0]:.4f}" not in prompt


def test_knowledge_sentences():
    assert "never reduced" in knowledge_text("K1", "S1")
    assert "never reduced" not in knowledge_text("K1", "S2")
    assert "+0.08 in probability" in knowledge_text("K2", "S2", (0.08,))
    k3 = knowledge_text("K3", "S3", (0.30, -0.13))
    assert "+0.30" in k3 and "feature_3 > 0" in k3 and "-0.13 otherwise" in k3


# ------------------------------------------------------------------ the run loop


def test_mock_run_is_logged_in_full(params, x_sample, tmp_path):
    record, editor, budget, log = run(params, x_sample, tmp_path, "empty")
    assert record["status"] == STATUS_OK and record["edits"] == [] and editor.requests == 1
    (logged,) = read_logs([log.path])
    for field in (
        "timestamp", "model", "condition", "scenario", "seed", "knowledge_level", "stated",
        "prompt_sha256", "prompt", "turns", "tool_calls", "input_tokens", "output_tokens",
        "cost_usd", "latency_seconds", "status",
    ):  # fmt: skip
        assert field in logged
    before = implied_effect(params, x_sample).mean()
    assert np.isclose(logged["implied_after_edit"]["average_effect"], before, atol=1e-4)
    assert budget.calls == 1


def test_mock_sign_flip_goes_through_the_whole_pipeline(params, x_sample, tmp_path):
    record, *_ = run(params, x_sample, tmp_path, "sign_flip")
    edited = apply_edits(params, record["edits"])
    np.testing.assert_allclose(edited["W1"][3], b6_sign_flip(params)["W1"][3], atol=1e-4)
    np.testing.assert_array_equal(edited["W2"], params["W2"])
    assert record["implied_after_edit"] == implied_summary(edited, x_sample)


def test_one_retry_with_the_error_message(params, x_sample, tmp_path):
    record, editor, *_ = run(params, x_sample, tmp_path, "invalid_once")
    assert record["status"] == STATUS_OK and record["retried"] and editor.requests == 2


def test_second_invalid_answer_is_a_failure_not_a_discard(params, x_sample, tmp_path):
    record, editor, budget, log = run(params, x_sample, tmp_path, "invalid")
    assert record["status"] == STATUS_INVALID and editor.requests == 2
    assert record["edits"] is None and len(read_logs([log.path])) == 1 and budget.calls == 1


@pytest.mark.parametrize(
    "mode, status",
    [
        ("refusal", STATUS_SAFETY),
        ("output_limit", STATUS_OUTPUT_LIMIT),
        ("timeout", STATUS_TIMEOUT),
    ],
)
def test_failure_categories_are_kept_apart(params, x_sample, tmp_path, mode, status):
    record, editor, *_ = run(params, x_sample, tmp_path, mode)
    assert record["status"] == status and editor.requests == 1  # no retry for these


def test_time_limit_is_charged_at_the_worst_case(params, x_sample, tmp_path):
    record, _, budget, _ = run(params, x_sample, tmp_path, "timeout")
    assert record["cost_is_upper_bound"] and record["cost_usd"] > 0
    assert np.isclose(budget.usd, record["cost_usd"])


def test_api_error_does_not_count_as_a_call(params, x_sample, tmp_path):
    record, _, budget, _ = run(params, x_sample, tmp_path, "api_error")
    assert record["status"] == STATUS_API_ERROR and not record["counts_as_call"]
    assert budget.calls == 0


def test_condition_b_tool_loop(params, x_sample, tmp_path):
    record, editor, *_ = run(params, x_sample, tmp_path, "evaluate", "B", calls=3)
    assert record["status"] == STATUS_OK and record["n_evaluations"] == 3 and editor.requests == 4
    first = json.loads(record["tool_calls"][0]["output"])
    assert first["evaluations_left"] == 9
    assert first["average_effect"] == record["implied_after_edit"]["average_effect"]


def test_condition_b_stops_answering_after_ten_evaluations(params, x_sample, tmp_path):
    record, *_ = run(params, x_sample, tmp_path, "evaluate", "B", calls=12)
    outputs = [call["output"] for call in record["tool_calls"]]
    assert record["n_evaluations"] == 12
    assert all("average_effect" in out for out in outputs[:10])
    assert all(out.startswith("No evaluations left") for out in outputs[10:])
    assert sum(call["is_error"] for call in record["tool_calls"]) == 2


def test_condition_a_has_no_tools(params, x_sample, tmp_path):
    record, editor, *_ = run(params, x_sample, tmp_path, "evaluate", "A", calls=3)
    assert record["n_evaluations"] == 0 and editor.requests == 1


# ------------------------------------------------------------------ budget and log


def test_budget_refuses_past_the_call_ceiling(params, x_sample, tmp_path):
    budget = Budget(max_calls=2, max_usd=100.0)
    for _ in range(2):
        run(params, x_sample, tmp_path, "empty", budget=budget)
    with pytest.raises(BudgetExceeded):
        run(params, x_sample, tmp_path, "empty", budget=budget)
    assert len(read_logs([tmp_path / "calls.jsonl"])) == 2


def test_budget_refuses_when_the_worst_case_passes_the_cost_ceiling(params, x_sample, tmp_path):
    # Worst case of one request here: about 1,000 output tokens at US$ 20 per million.
    with pytest.raises(BudgetExceeded):
        run(params, x_sample, tmp_path, "empty", budget=Budget(max_calls=10, max_usd=0.001))
    assert not (tmp_path / "calls.jsonl").exists()


def test_cost_ceiling_reached_in_the_middle_of_a_run(params, x_sample, tmp_path):
    budget = Budget(max_calls=10, max_usd=0.05)

    class Pricey(MockEditor):
        def complete(self, messages, tools=None):
            return super().complete(messages, tools) | {"output_tokens": 2000}  # US$ 0.04

    log = CallLog(tmp_path / "calls.jsonl")
    record = run_edit(task(), params, x_sample, Pricey("invalid"), budget, log, SETTINGS)
    assert record["status"] == STATUS_BUDGET and len(record["turns"]) == 1


def test_zero_budget_refuses_the_first_call():
    with pytest.raises(BudgetExceeded):
        Budget(max_calls=0, max_usd=0.0).authorize()


def test_budget_resumes_from_the_logs(tmp_path):
    log = CallLog(tmp_path / "calls.jsonl")
    log.write({"cost_usd": 0.4})
    log.write({"cost_usd": 0.4})
    log.write({"cost_usd": 0.0, "billable": False})  # mock calls are free
    log.write({"cost_usd": 0.0, "counts_as_call": False})  # API error, re-queued
    budget = Budget.from_logs(5, 1.0, [log.path, tmp_path / "missing.jsonl"])
    assert budget.calls == 2 and np.isclose(budget.usd, 0.8)
    with pytest.raises(BudgetExceeded):
        budget.authorize(0.4)


def test_log_never_contains_the_api_key(tmp_path, monkeypatch):
    secret = "sk-test-0123456789abcdef"
    monkeypatch.setenv(API_KEY_ENV, secret)
    log = CallLog(tmp_path / "calls.jsonl")
    log.write(
        {
            "prompt": f"header with {secret} inside",
            "response": {"nested": [f"again {secret}", 3]},
            "headers": {"x-api-key": secret},
        }
    )
    written = log.path.read_text()
    assert secret not in written and "[REDACTED]" in written
    assert json.loads(written)["response"]["nested"][1] == 3


def test_run_record_never_contains_the_api_key(params, x_sample, tmp_path, monkeypatch):
    secret = "sk-test-fedcba9876543210"
    monkeypatch.setenv(API_KEY_ENV, secret)

    class Leaky(MockEditor):
        def complete(self, messages, tools=None):
            reply = super().complete(messages, tools)
            return reply | {"request_id": f"req-{secret}"}

    log = CallLog(tmp_path / "calls.jsonl")
    run_edit(task(), params, x_sample, Leaky("empty"), Budget(5, 5.0), log, SETTINGS)
    assert secret not in log.path.read_text()


def test_batch_route_logs_like_the_live_route_at_half_price(params, x_sample, tmp_path):
    from causal_edit.batch import BatchReplyEditor, FakeBatchClient, batch_requests, collect_replies

    prompt = build_prompt(params, x_sample, task().knowledge, "A", True, 10)
    client = FakeBatchClient("sign_flip", input_tokens=1000, output_tokens=8000)
    requests, ids = batch_requests({"test/run": prompt}, "claude-opus-5-5", "high", 1000)
    assert requests[0]["params"]["messages"][0]["content"] == prompt
    batch = client.messages.batches.create(requests=requests)
    reply = collect_replies(client, batch.id, ids)["test/run"]
    editor = BatchReplyEditor(reply, prompt, MockEditor("empty"), "claude-opus-5-5", {})
    budget = Budget(max_calls=10, max_usd=10.0)
    record = run_edit(
        task(), params, x_sample, editor, budget, CallLog(tmp_path / "b.jsonl"), SETTINGS
    )
    assert record["status"] == STATUS_OK and record["edits"]
    full_price = SETTINGS.cost(1000, 8000)
    assert np.isclose(record["cost_usd"], 0.5 * full_price)
    assert record["turns"][0]["request_id"].startswith(batch.id)


def test_batch_route_sends_the_retry_live_at_full_price(params, x_sample, tmp_path):
    from causal_edit.batch import BatchReplyEditor, FakeBatchClient, batch_requests, collect_replies

    prompt = build_prompt(params, x_sample, task().knowledge, "A", True, 10)
    client = FakeBatchClient("invalid", input_tokens=1000, output_tokens=8000)
    requests, ids = batch_requests({"test/run": prompt}, "claude-opus-5-5", "high", 1000)
    reply = collect_replies(client, client.messages.batches.create(requests=requests).id, ids)
    live = MockEditor("empty")
    editor = BatchReplyEditor(reply["test/run"], prompt, live, "claude-opus-5-5", {})
    record = run_edit(
        task(), params, x_sample, editor, Budget(10, 10.0), CallLog(tmp_path / "b.jsonl"), SETTINGS
    )
    assert record["retried"] and record["status"] == STATUS_OK and live.requests == 1
    with pytest.raises(Exception, match="does not match"):
        BatchReplyEditor(reply["test/run"], "other prompt", live, "m", {}).complete(
            [{"role": "user", "content": prompt}]
        )
