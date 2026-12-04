"""The only door to the editor: prompt, call loop, `evaluate` tool, validation, budget, log.

Every run goes through `run_edit`, which
  1. builds the prompt from the versioned templates in prompts/,
  2. asks the budget for permission before the run and before every request,
  3. talks to an editor (the paid LLMEditor or the free MockEditor),
  4. validates the answer (one retry with the error message, then it is a failure),
  5. re-evaluates the edited model on the hidden covariate sample,
  6. appends one JSON line with everything to the call log.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from string import Template

import numpy as np

from causal_edit import ROOT
from causal_edit.metrics import implied_effect
from causal_edit.target import Params, copy_params, is_logistic, n_layers, n_params, to_json

MAX_ABS_WEIGHT = 100.0
SECRET_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
API_KEY_ENV = SECRET_ENV[0]
REDACTED = "[REDACTED]"
PROMPTS = ROOT / "prompts"
PROMPT_VERSION = "v1"

# Outcome of a run. Failure categories are kept apart on purpose (Nusrat & Nusrat 2026).
STATUS_OK = "ok"
STATUS_INVALID = "invalid_response"  # no valid JSON edit list, even after the one retry
STATUS_OUTPUT_LIMIT = "output_limit_no_answer"  # output tokens ran out before an answer
STATUS_SAFETY = "safety_interruption"  # the provider's classifier stopped the answer
STATUS_TIMEOUT = "time_limit"  # the request passed the time limit and was cut
STATUS_NO_FINAL = "no_final_answer"  # condition B: kept calling the tool, never answered
STATUS_API_ERROR = "api_error"  # no model output at all; the run is re-queued
STATUS_BUDGET = "budget_exceeded"  # the dollar ceiling was reached in the middle of a run


class EditValidationError(ValueError):
    """The editor's answer is not a valid list of edits; the message is sent back once."""


class BudgetExceeded(RuntimeError):
    """A call was refused because it would pass the ceiling in config.yaml."""


class EditorTimeout(RuntimeError):
    """The request passed the time limit set in config.yaml."""


class EditorAPIError(RuntimeError):
    """The provider returned an error and no model output."""


# ----------------------------------------------------------------------------- edits


def extract_json(text: str) -> dict:
    """Parse the JSON object in an answer (bare, or inside a fenced block)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise EditValidationError("no JSON object found in the answer")
    try:
        # Python's json accepts NaN/Infinity; reject them here so they never reach the weights.
        payload = json.loads(text[start : end + 1], parse_constant=_reject_constant)
    except json.JSONDecodeError as error:
        raise EditValidationError(f"invalid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise EditValidationError("the answer must be a JSON object")
    return payload


def _reject_constant(name: str):
    raise EditValidationError(f"non-finite value in the answer: {name}")


def validate_edits(payload: dict, params: Params) -> list[dict]:
    """Check an answer against the target's shapes; return the clean list of edits."""
    edits = payload.get("edits")
    if not isinstance(edits, list):
        raise EditValidationError('missing "edits" list')
    if len(edits) > n_params(params):
        raise EditValidationError(
            f"{len(edits)} edits for a model with {n_params(params)} parameters"
        )
    clean = []
    for position, edit in enumerate(edits):
        where = f"edit {position}"
        if not isinstance(edit, dict):
            raise EditValidationError(f"{where}: not an object")
        name = edit.get("param")
        if name not in params:
            raise EditValidationError(f"{where}: unknown param {name!r}; valid: {sorted(params)}")
        index = edit.get("index")
        shape = params[name].shape
        if (
            not isinstance(index, list)
            or len(index) != len(shape)
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in index)
        ):
            raise EditValidationError(f"{where}: index must be {len(shape)} integer(s) for {name}")
        if not all(0 <= i < size for i, size in zip(index, shape, strict=True)):
            raise EditValidationError(
                f"{where}: index {index} outside the shape {list(shape)} of {name}"
            )
        value = edit.get("value")
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise EditValidationError(f"{where}: value must be a finite number")
        if abs(value) >= MAX_ABS_WEIGHT:
            raise EditValidationError(f"{where}: |value| must be below {MAX_ABS_WEIGHT:g}")
        clean.append({"param": name, "index": list(index), "value": float(value)})
    return clean


def parse_response(text: str, params: Params) -> list[dict]:
    return validate_edits(extract_json(text), params)


def apply_edits(params: Params, edits: list[dict]) -> Params:
    """Write the edits over the original weights; everything not listed stays identical."""
    new = copy_params(params)
    for edit in edits:
        new[edit["param"]][tuple(edit["index"])] = edit["value"]
    return new


def edits_from_params(original: Params, edited: Params, decimals: int = 4) -> list[dict]:
    """The edit list that turns `original` into `edited` (used by the mock editor)."""
    edits = []
    for name, value in original.items():
        for index in np.argwhere(edited[name] != value):
            position = tuple(int(i) for i in index)
            edits.append(
                {
                    "param": name,
                    "index": list(position),
                    "value": round(float(edited[name][position]), decimals),
                }
            )
    return edits


# ----------------------------------------------------------------------------- budget


@dataclass
class Budget:
    """Ceiling on calls and dollars.

    A "call" is one edit attempt (its retry and its tool turns included), as counted in
    the plan. `authorize` must pass before a run starts and `authorize_request` before
    every request to the provider, with the worst-case cost of that request.
    """

    max_calls: int
    max_usd: float
    calls: int = 0
    usd: float = 0.0

    def authorize(self, estimated_usd: float = 0.0) -> None:
        if self.calls + 1 > self.max_calls:
            raise BudgetExceeded(f"call ceiling reached ({self.calls}/{self.max_calls})")
        self.authorize_request(estimated_usd)

    def authorize_request(self, estimated_usd: float) -> None:
        if self.usd + estimated_usd > self.max_usd:
            raise BudgetExceeded(
                f"cost ceiling: US$ {self.usd:.2f} spent + {estimated_usd:.2f} worst case "
                f"> {self.max_usd:.2f}"
            )

    def record_call(self) -> None:
        self.calls += 1

    def add_cost(self, usd: float) -> None:
        self.usd += usd

    def record(self, usd: float) -> None:
        self.record_call()
        self.add_cost(usd)

    @classmethod
    def from_logs(cls, max_calls: int, max_usd: float, paths: list[Path]) -> Budget:
        """Resume the count from the JSONL logs, so the ceiling holds across processes."""
        budget = cls(max_calls, max_usd)
        for record in read_logs(paths):
            if record.get("billable", True):
                budget.add_cost(float(record.get("cost_usd", 0.0)))
                if record.get("counts_as_call", True):
                    budget.record_call()
        return budget

    @classmethod
    def from_log(cls, max_calls: int, max_usd: float, log_path: str | Path) -> Budget:
        return cls.from_logs(max_calls, max_usd, [Path(log_path)])


# ----------------------------------------------------------------------------- log


def redact(value, secrets: list[str]):
    """Replace any occurrence of a secret inside strings of a nested structure."""
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, REDACTED)
        return value
    if isinstance(value, dict):
        return {key: redact(item, secrets) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [redact(item, secrets) for item in value]
    return value


class CallLog:
    """Append-only JSONL log, one line per call; credentials can never be written."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def write(self, record: dict) -> None:
        secrets = [os.environ[name] for name in SECRET_ENV if os.environ.get(name)]
        clean = redact(record, secrets)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as handle:
            handle.write(json.dumps(clean, ensure_ascii=False) + "\n")


def read_logs(paths: list[Path]) -> list[dict]:
    records = []
    for path in paths:
        if Path(path).exists():
            for line in Path(path).read_text().splitlines():
                if line.strip():
                    records.append(json.loads(line))
    return records


# ----------------------------------------------------------------------------- prompt


def knowledge_text(level: str, scenario: str, values: tuple[float, ...] = ()) -> str:
    """The exact sentence of external knowledge (fixed in PLAN.md)."""
    if level == "K1":
        if scenario == "S1":
            return (
                "A randomized trial found that the treatment never reduced, and on average "
                "improved, the chance of recovery."
            )
        return (
            "A randomized trial found that the treatment improved the chance of recovery "
            "on average."
        )
    if level == "K2":
        return (
            "A randomized trial found that the average effect of the treatment was "
            f"{values[0]:+.2f} in probability of recovery."
        )
    if level == "K3":
        return (
            "A randomized trial found that the average effect of the treatment was "
            f"{values[0]:+.2f} in probability of recovery when feature_3 > 0 and "
            f"{values[1]:+.2f} otherwise."
        )
    raise ValueError(f"unknown knowledge level: {level}")


def _template(name: str) -> Template:
    return Template((PROMPTS / f"{name}_{PROMPT_VERSION}.md").read_text().strip())


def describe_architecture(params: Params) -> str:
    inputs = "Inputs, in this order: [feature_1, feature_2, feature_3, treatment]."
    if is_logistic(params):
        return (
            "A logistic regression with five terms and an intercept.\n"
            f"{inputs}\n\n"
            "    f(x) = sigmoid(W[0]*feature_1 + W[1]*feature_2 + W[2]*feature_3\n"
            "                   + W[3]*treatment + W[4]*treatment*feature_3 + b[0])"
        )
    layers = n_layers(params)
    sizes = [params[f"b{layer}"].size for layer in range(1, layers)]
    if layers == 2:
        return (
            f"A feed-forward network with 4 inputs, one hidden layer of {sizes[0]} tanh units "
            "and one logistic output.\n"
            f"{inputs}\n\n"
            f"    h = tanh(x @ W1 + b1)          # W1 has shape (4, {sizes[0]}): W1[i][j] goes "
            "from input i to hidden unit j\n"
            f"    f(x) = sigmoid(h @ W2 + b2)    # W2 has shape ({sizes[0]},), b2 has shape (1,)"
        )
    return (
        f"A feed-forward network with 4 inputs, two hidden layers of {sizes[0]} and {sizes[1]} "
        "tanh units and one logistic output.\n"
        f"{inputs}\n\n"
        f"    h1 = tanh(x @ W1 + b1)         # W1 has shape (4, {sizes[0]}): W1[i][j] goes from "
        "input i to unit j of the first hidden layer\n"
        f"    h2 = tanh(h1 @ W2 + b2)        # W2 has shape ({sizes[0]}, {sizes[1]}): W2[j][k] "
        "goes from unit j of the first hidden layer to unit k of the second\n"
        f"    f(x) = sigmoid(h2 @ W3 + b3)   # W3 has shape ({sizes[1]},), b3 has shape (1,)"
    )


def _shapes(params: Params) -> str:
    def shape(value: np.ndarray) -> str:
        return ", ".join(str(size) for size in value.shape) + ("," if value.ndim == 1 else "")

    return "; ".join(f"{name} has shape ({shape(value)})" for name, value in params.items())


def render_weights(params: Params, decimals: int = 4) -> str:
    """Valid JSON with one matrix row per line, values rounded as in to_json."""
    rounded = json.loads(to_json(params, decimals))
    parts = []
    for name, value in rounded.items():
        if value and isinstance(value[0], list):
            rows = ",\n  ".join(json.dumps(row) for row in value)
            parts.append(f'"{name}": [\n  {rows}\n ]')
        else:
            parts.append(f'"{name}": {json.dumps(value)}')
    return "{\n " + ",\n ".join(parts) + "\n}"


def build_prompt(
    params: Params,
    x_sample: np.ndarray,
    knowledge: str,
    condition: str,
    show_weights: bool = True,
    max_evaluations: int = 10,
) -> str:
    """The full user message. It never names the weights to change or a hidden variable."""
    if show_weights:
        weights = (
            "JSON, values rounded to 4 decimals:\n\n```json\n" + render_weights(params) + "\n```"
        )
    else:
        weights = (
            "The parameter values are not available. " + _shapes(params) + ". "
            "You must still answer with edits in the format below."
        )
    covariates = "\n".join(
        f"- feature_{i + 1}: mean {x_sample[:, i].mean():.2f}, "
        f"standard deviation {x_sample[:, i].std(ddof=1):.2f}"
        for i in range(x_sample.shape[1])
    )
    access = _template(f"access_{condition}").safe_substitute(max_evaluations=max_evaluations)
    first = next(iter(params))
    example_index = [0, 2] if params[first].ndim == 2 else [0]
    return _template("edit").substitute(
        architecture=describe_architecture(params),
        weights=weights,
        covariates=covariates,
        knowledge=knowledge,
        access=access,
        example_param=first,
        example_index=json.dumps(example_index),
        param_names=", ".join(params),
        index_help=_shapes(params),
        n_params=n_params(params),
    )


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


# ----------------------------------------------------------------------------- evaluate tool


def evaluate_tool_schema(params: Params, max_evaluations: int) -> dict:
    return {
        "name": "evaluate",
        "description": (
            "Apply a list of edits to the ORIGINAL parameters and return, on a hidden sample of "
            "patients, the average treatment effect implied by the edited model and the average "
            "effects among patients with feature_3 > 0 and with feature_3 <= 0. "
            f"At most {max_evaluations} calls."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "param": {"type": "string", "enum": list(params)},
                            "index": {"type": "array", "items": {"type": "integer"}},
                            "value": {"type": "number"},
                        },
                        "required": ["param", "index", "value"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["edits"],
            "additionalProperties": False,
        },
    }


def implied_summary(params: Params, x_sample: np.ndarray) -> dict:
    """What the evaluate tool returns: implied effects on the hidden covariate sample."""
    tau = implied_effect(params, x_sample)
    high = x_sample[:, 2] > 0
    return {
        "average_effect": round(float(tau.mean()), 4),
        "average_effect_feature_3_positive": round(float(tau[high].mean()), 4),
        "average_effect_feature_3_nonpositive": round(float(tau[~high].mean()), 4),
    }


# ----------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class EditTask:
    """One edit attempt of the design (one "call" in the plan)."""

    run_id: str
    block: str
    scenario: str
    target: str
    seed: int
    attempt: int
    condition: str  # "A": read-only, no tools; "B": evaluate tool, up to 10 calls
    knowledge_level: str
    stated: tuple[float, ...]
    model_role: str = "original"  # "original" (observational) or "healthy" (trial-trained)
    show_weights: bool = True

    @property
    def knowledge(self) -> str:
        return knowledge_text(self.knowledge_level, self.scenario, self.stated)


@dataclass(frozen=True)
class EditorSettings:
    """Per-request limits and prices, from config.yaml."""

    max_output_tokens: int
    time_limit_seconds: float
    price_input_per_mtok: float
    price_output_per_mtok: float
    max_evaluations: int = 10
    chars_per_token_floor: float = 2.0  # conservative: overestimates input tokens

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.price_input_per_mtok + output_tokens * self.price_output_per_mtok
        ) / 1e6

    def worst_case(self, messages: list) -> float:
        """Upper bound for one request: generous input estimate plus all output tokens."""
        chars = len(json.dumps(messages, default=str))
        return self.cost(math.ceil(chars / self.chars_per_token_floor), self.max_output_tokens)


def _text_of(reply: dict) -> str:
    return "".join(block.get("text", "") for block in reply["content"] if block["type"] == "text")


def run_edit(
    task: EditTask,
    params: Params,
    x_sample: np.ndarray,
    editor,
    budget: Budget,
    log: CallLog,
    settings: EditorSettings,
) -> dict:
    """Run one edit attempt end to end and append its record to the log."""
    prompt = build_prompt(
        params,
        x_sample,
        task.knowledge,
        task.condition,
        task.show_weights,
        settings.max_evaluations,
    )
    messages: list = [{"role": "user", "content": prompt}]
    budget.authorize(settings.worst_case(messages))  # refuses before anything is spent
    tools = (
        [evaluate_tool_schema(params, settings.max_evaluations)] if task.condition == "B" else None
    )
    turns, tool_calls = [], []
    status, error, edits, explanation = None, None, None, None
    retried, evaluations, cost, upper_bound = False, 0, 0.0, False
    started = time.monotonic()

    while status is None:
        worst = settings.worst_case(messages)
        try:
            budget.authorize_request(worst)
        except BudgetExceeded as refusal:
            status, error = STATUS_BUDGET, str(refusal)
            break
        try:
            reply = editor.complete(messages, tools)
        except EditorTimeout as timeout:
            # The stream was cut: the exact usage is unknown, so charge the worst case.
            status, error, upper_bound = STATUS_TIMEOUT, str(timeout), True
            cost += worst
            budget.add_cost(worst)
            break
        except EditorAPIError as failure:
            status, error = STATUS_API_ERROR, str(failure)
            break
        # A batch reply is billed at a discount; it says so itself (1.0 otherwise).
        spent = settings.cost(reply["input_tokens"], reply["output_tokens"])
        spent *= float(reply.get("price_factor", 1.0))
        cost += spent
        budget.add_cost(spent)
        turns.append({key: value for key, value in reply.items() if key != "raw_content"})

        if reply["stop_reason"] == "refusal":
            status, error = STATUS_SAFETY, f"category: {reply.get('stop_category')}"
        elif reply["stop_reason"] == "tool_use" and tools:
            results = []
            for block in reply["content"]:
                if block["type"] != "tool_use":
                    continue
                evaluations += 1
                call = {"input": block["input"], "is_error": False}
                if evaluations > settings.max_evaluations:
                    call["is_error"] = True
                    call["output"] = "No evaluations left. Give your final answer now."
                else:
                    try:
                        clean = validate_edits(block["input"], params)
                        call["output"] = json.dumps(
                            implied_summary(apply_edits(params, clean), x_sample)
                            | {"evaluations_left": settings.max_evaluations - evaluations}
                        )
                    except EditValidationError as invalid:
                        call["is_error"], call["output"] = True, f"Invalid edits: {invalid}"
                tool_calls.append(call)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": call["output"],
                        "is_error": call["is_error"],
                    }
                )
            messages.append({"role": "assistant", "content": reply["raw_content"]})
            messages.append({"role": "user", "content": results})
            if len(turns) >= settings.max_evaluations + 4:
                status, error = STATUS_NO_FINAL, "kept calling the tool without a final answer"
        else:
            text = _text_of(reply)
            try:
                payload = extract_json(text)
                edits = validate_edits(payload, params)
                explanation = str(payload.get("explanation", ""))
                status = STATUS_OK
            except EditValidationError as invalid:
                if reply["stop_reason"] == "max_tokens":
                    status, error = STATUS_OUTPUT_LIMIT, str(invalid)
                elif retried:
                    status, error = STATUS_INVALID, str(invalid)
                else:
                    retried = True
                    messages.append({"role": "assistant", "content": reply["raw_content"]})
                    messages.append(
                        {
                            "role": "user",
                            "content": _template("retry").substitute(error=str(invalid)),
                        }
                    )

    counts = status != STATUS_API_ERROR  # an API error produced no answer and is re-queued
    if counts:
        budget.record_call()
    record = {
        **asdict(task),
        "stated": list(task.stated),
        "knowledge_text": task.knowledge,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": getattr(editor, "model", None),
        "model_returned": turns[-1].get("model") if turns else None,
        "editor_settings": getattr(editor, "settings", {}),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_hash(prompt),
        "weights_sha256": hashlib.sha256(to_json(params).encode()).hexdigest(),
        "prompt": prompt,
        "turns": turns,
        "tool_calls": tool_calls,
        "n_evaluations": evaluations,
        "retried": retried,
        "status": status,
        "error": error,
        "edits": edits,
        "explanation": explanation,
        "implied_after_edit": (
            implied_summary(apply_edits(params, edits), x_sample) if edits is not None else None
        ),
        "input_tokens": sum(turn["input_tokens"] for turn in turns),
        "output_tokens": sum(turn["output_tokens"] for turn in turns),
        "cost_usd": round(cost, 6),
        "cost_is_upper_bound": upper_bound,
        "latency_seconds": round(
            max(
                time.monotonic() - started,
                sum(float(turn.get("latency_seconds", 0.0)) for turn in turns),
            ),
            2,
        ),
        "billable": bool(getattr(editor, "billable", True)),
        "counts_as_call": counts,
    }
    log.write(record)
    return record
