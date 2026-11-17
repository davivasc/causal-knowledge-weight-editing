"""Run one block of edit attempts through the harness.

    python scripts/run_llm.py --block pilot --dry-run       # what would run, and its worst case
    python scripts/run_llm.py --block pilot --mock empty    # whole pipeline, no network, no cost
    python scripts/run_llm.py --block pilot                 # PAID: needs the ceilings in config.yaml

Paid runs append to logs/<block>.jsonl; mock runs to logs/mock/ (git-ignored). A block can be
interrupted and resumed: attempts already in the log are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys

from causal_edit import ROOT, load_config
from causal_edit.analysis import model_for
from causal_edit.design import BLOCKS, build_tasks
from causal_edit.editors import LLMEditor, MockEditor
from causal_edit.harness import (
    STATUS_API_ERROR,
    STATUS_BUDGET,
    Budget,
    BudgetExceeded,
    CallLog,
    EditorSettings,
    build_prompt,
    read_logs,
    run_edit,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--block", required=True, choices=BLOCKS)
    parser.add_argument("--mock", metavar="MODE", help="use the free MockEditor in this mode")
    parser.add_argument("--dry-run", action="store_true", help="list what would run and stop")
    args = parser.parse_args()

    config = load_config()
    editor_cfg = config["editor"]
    if args.mock and editor_cfg.get("main_condition") is None:
        config = config | {"editor": editor_cfg | {"main_condition": "A"}}
    settings = EditorSettings(
        max_output_tokens=editor_cfg["max_output_tokens"],
        time_limit_seconds=editor_cfg["time_limit_seconds"],
        price_input_per_mtok=editor_cfg["price_input_per_mtok"],
        price_output_per_mtok=editor_cfg["price_output_per_mtok"],
        max_evaluations=editor_cfg["max_evaluations"],
    )
    tasks = build_tasks(config, args.block, load_truths(config))
    logs = ROOT / "logs" / ("mock" if args.mock else "")
    log = CallLog(logs / f"{args.block}.jsonl")
    done = {r["run_id"] for r in read_logs([log.path]) if r["status"] != STATUS_API_ERROR}
    pending = [task for task in tasks if task.run_id not in done]

    if args.mock:
        budget = Budget(max_calls=10**9, max_usd=1e9)
    else:
        budget = Budget.from_logs(
            editor_cfg["max_calls"], editor_cfg["max_usd"], sorted((ROOT / "logs").glob("*.jsonl"))
        )
    print(
        f"block {args.block}: {len(pending)} of {len(tasks)} attempts pending | "
        f"budget: {budget.calls}/{budget.max_calls} calls, "
        f"US$ {budget.usd:.2f}/{budget.max_usd:.2f}"
    )

    def inputs(task):
        scenario = get_scenario(task.scenario, config)
        params = model_for(config, scenario, task.target, task.seed, task.model_role)
        return params, covariate_sample(task.seed, config["data"]["m_covariates"])

    if args.dry_run:
        for task in pending:
            params, x_sample = inputs(task)
            prompt = build_prompt(
                params, x_sample, task.knowledge, task.condition, task.show_weights,
                settings.max_evaluations,
            )  # fmt: skip
            worst = settings.worst_case([{"role": "user", "content": prompt}])
            print(
                f"  {task.run_id}: prompt {len(prompt):,} chars, worst case US$ {worst:.2f}/request"
            )
        return
    if not args.mock and (editor_cfg["max_calls"] <= 0 or editor_cfg["max_usd"] <= 0):
        sys.exit(
            "Refused: set editor.max_calls and editor.max_usd in config.yaml (approved budget)."
        )
    if not args.mock and not str(editor_cfg["model"]).startswith("claude"):
        sys.exit(
            f"Refused: LLMEditor talks to the Anthropic API and editor.model is "
            f"{editor_cfg['model']!r}. The logged runs with that model were made through "
            "scripts/harness_step.py (see README, 'How the LLM runs were made'). To run this "
            "script, set editor.model to a Claude model and record the change in PLAN.md."
        )

    editor = (
        MockEditor(args.mock)
        if args.mock
        else LLMEditor(
            editor_cfg["model"],
            editor_cfg["effort"],
            editor_cfg["max_output_tokens"],
            editor_cfg["time_limit_seconds"],
        )
    )
    for number, task in enumerate(pending, 1):
        params, x_sample = inputs(task)
        try:
            record = run_edit(task, params, x_sample, editor, budget, log, settings)
        except BudgetExceeded as refusal:
            sys.exit(f"Refused by the budget before the call: {refusal}")
        implied = record["implied_after_edit"]
        print(
            f"[{number}/{len(pending)}] {task.run_id}: {record['status']}"
            f" | edits {len(record['edits'] or [])}"
            f" | implied ATE {implied['average_effect'] if implied else '—'}"
            f" | tokens {record['input_tokens']:,} in, {record['output_tokens']:,} out"
            f" | US$ {record['cost_usd']:.3f} | {record['latency_seconds']:.0f} s"
            f" | total US$ {budget.usd:.2f}"
        )
        if record["status"] in {STATUS_API_ERROR, STATUS_BUDGET}:
            sys.exit(f"Stopped: {record['status']}: {record['error']}")


if __name__ == "__main__":
    main()
