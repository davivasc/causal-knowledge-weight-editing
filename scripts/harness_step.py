"""Helper CLI for bridging workflow subagents with the exact run_edit harness in src/causal_edit.

This is how the 100 logged runs were made: `prepare` printed the prompts, an agent
orchestrator sent each prompt to a separate subagent, and `commit` replayed the recorded
answer through `run_edit`, which validated, scored and logged it. What the log can and
cannot vouch for under this route:

  - prompt, answer, edits, validation and implied effects are exact;
  - `model` / `model_returned` are the configured name, not a string returned by an API,
    and there is no request id;
  - token counts are estimates (characters / 4) unless the orchestrator supplied them;
  - latency is whatever the orchestrator reported (here: time since the batch was sent);
  - output and time limits are not enforced, and reasoning is not captured;
  - condition B is only logged faithfully if the orchestrator records every tool turn
    in the turns file (it did not: see the PLAN.md changelog).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from causal_edit import ROOT, load_config
from causal_edit.analysis import model_for
from causal_edit.design import build_tasks
from causal_edit.harness import (
    STATUS_API_ERROR,
    Budget,
    CallLog,
    EditorSettings,
    EditValidationError,
    _template,
    apply_edits,
    build_prompt,
    extract_json,
    implied_summary,
    read_logs,
    run_edit,
    validate_edits,
)
from causal_edit.pipeline import covariate_sample
from causal_edit.scenarios import get_scenario, population_truth


def load_truths(config: dict) -> dict:
    path = ROOT / "results" / "truth.json"
    if path.exists():
        return json.loads(path.read_text())
    data = config["data"]
    return {
        name: population_truth(get_scenario(name, config), data["n_population"], data["eval_seed"])
        for name in config["scenarios"]
    }


def _find_task(config: dict, block: str, run_id: str):
    tasks = build_tasks(config, block, load_truths(config))
    for task in tasks:
        if task.run_id == run_id:
            scenario = get_scenario(task.scenario, config)
            params = model_for(config, scenario, task.target, task.seed, task.model_role)
            x_sample = covariate_sample(task.seed, config["data"]["m_covariates"])
            return task, params, x_sample
    raise KeyError(f"unknown run_id {run_id!r} in block {block!r}")


class ReplayEditor:
    """Replays recorded turns from an isolated Gemini workflow agent through run_edit."""

    billable = True

    def __init__(
        self, model: str, effort: str, max_output_tokens: int, time_limit: float, turns: list[dict]
    ):
        self.model = model
        self.turns = list(turns)
        self.cursor = 0
        self.settings = {
            "sdk": "antigravity-workflow-subagent",
            "usage": "tokens estimated as characters / 4 unless reported in the turn",
            "effort": effort,
            "max_output_tokens": max_output_tokens,
            "time_limit_seconds": time_limit,
            "fallbacks": None,
        }

    def complete(self, messages: list, tools: list | None = None) -> dict:
        turn = self.turns[self.cursor]
        self.cursor += 1
        prompt_chars = len(json.dumps(messages, default=str))
        out_chars = len(json.dumps(turn["content"], default=str))
        in_tok = turn.get("input_tokens") or math.ceil(prompt_chars / 4.0)
        out_tok = turn.get("output_tokens") or math.ceil(out_chars / 4.0)
        return {
            "content": turn["content"],
            "raw_content": turn["content"],
            "stop_reason": turn.get("stop_reason", "end_turn"),
            "stop_category": None,
            "model": self.model,
            "request_id": turn.get("request_id"),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "latency_seconds": round(float(turn.get("latency_seconds", 0.0)), 2),
        }


def cmd_prepare(args) -> None:
    config = load_config()
    settings = config["editor"]
    tasks = build_tasks(config, args.block, load_truths(config))
    log_path = ROOT / "logs" / f"{args.block}.jsonl"
    done = {r["run_id"] for r in read_logs([log_path]) if r["status"] != STATUS_API_ERROR}
    pending = []
    for task in tasks:
        if task.run_id in done:
            continue
        scenario = get_scenario(task.scenario, config)
        params = model_for(config, scenario, task.target, task.seed, task.model_role)
        x_sample = covariate_sample(task.seed, config["data"]["m_covariates"])
        prompt = build_prompt(
            params,
            x_sample,
            task.knowledge,
            task.condition,
            task.show_weights,
            settings["max_evaluations"],
        )
        pending.append(
            {
                "run_id": task.run_id,
                "block": task.block,
                "condition": task.condition,
                "max_evaluations": settings["max_evaluations"],
                "prompt": prompt,
            }
        )
    print(json.dumps(pending))


def cmd_eval_tool(args) -> None:
    config = load_config()
    _, params, x_sample = _find_task(config, args.block, args.run_id)
    max_evals = config["editor"]["max_evaluations"]
    payload = json.loads(Path(args.input_file).read_text())
    evaluations = int(args.evaluations)
    if evaluations > max_evals:
        out = {"is_error": True, "output": "No evaluations left. Give your final answer now."}
    else:
        try:
            clean = validate_edits(payload, params)
            summary = implied_summary(apply_edits(params, clean), x_sample) | {
                "evaluations_left": max_evals - evaluations
            }
            out = {"is_error": False, "output": json.dumps(summary)}
        except EditValidationError as invalid:
            out = {"is_error": True, "output": f"Invalid edits: {invalid}"}
    print(json.dumps(out))


def cmd_validate(args) -> None:
    config = load_config()
    _, params, _ = _find_task(config, args.block, args.run_id)
    text = Path(args.text_file).read_text()
    try:
        payload = extract_json(text)
        validate_edits(payload, params)
        print(json.dumps({"ok": True}))
    except EditValidationError as invalid:
        retry_prompt = _template("retry").substitute(error=str(invalid))
        print(json.dumps({"ok": False, "error": str(invalid), "retry_prompt": retry_prompt}))


def cmd_commit(args) -> None:
    config = load_config()
    editor_cfg = config["editor"]
    task, params, x_sample = _find_task(config, args.block, args.run_id)
    turns = json.loads(Path(args.turns_file).read_text())
    editor = ReplayEditor(
        editor_cfg["model"],
        editor_cfg["effort"],
        editor_cfg["max_output_tokens"],
        editor_cfg["time_limit_seconds"],
        turns,
    )
    settings = EditorSettings(
        max_output_tokens=editor_cfg["max_output_tokens"],
        time_limit_seconds=editor_cfg["time_limit_seconds"],
        price_input_per_mtok=editor_cfg["price_input_per_mtok"],
        price_output_per_mtok=editor_cfg["price_output_per_mtok"],
        max_evaluations=editor_cfg["max_evaluations"],
    )
    log = CallLog(ROOT / "logs" / f"{args.block}.jsonl")
    # Same ceilings as scripts/run_llm.py, counted over every log: a replayed run is a call.
    budget = Budget.from_logs(
        editor_cfg["max_calls"], editor_cfg["max_usd"], sorted((ROOT / "logs").glob("*.jsonl"))
    )
    record = run_edit(task, params, x_sample, editor, budget, log, settings)
    print(
        json.dumps(
            {
                "run_id": record["run_id"],
                "status": record["status"],
                "n_edits": len(record["edits"]) if record["edits"] is not None else None,
                "implied_after_edit": record["implied_after_edit"],
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--block", required=True)

    p_eval = sub.add_parser("eval_tool")
    p_eval.add_argument("--block", required=True)
    p_eval.add_argument("--run-id", required=True)
    p_eval.add_argument("--evaluations", type=int, required=True)
    p_eval.add_argument("--input-file", required=True)

    p_val = sub.add_parser("validate")
    p_val.add_argument("--block", required=True)
    p_val.add_argument("--run-id", required=True)
    p_val.add_argument("--text-file", required=True)

    p_com = sub.add_parser("commit")
    p_com.add_argument("--block", required=True)
    p_com.add_argument("--run-id", required=True)
    p_com.add_argument("--turns-file", required=True)

    args = parser.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "eval_tool":
        cmd_eval_tool(args)
    elif args.cmd == "validate":
        cmd_validate(args)
    elif args.cmd == "commit":
        cmd_commit(args)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
