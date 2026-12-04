"""Re-run a block of condition-A attempts through the Message Batches API (half price).

    python scripts/run_batch.py submit  --block pilot --dry-run   # count, worst case, no call
    python scripts/run_batch.py submit  --block pilot --mock empty   # whole route, no network
    python scripts/run_batch.py submit  --block pilot             # PAID: needs api_rerun ceilings
    python scripts/run_batch.py collect --block pilot             # when the batch has ended

Settings come from the `api_rerun` block of config.yaml, which overrides `editor`. Records go
to logs/api/<block>.jsonl (mock: logs/mock/api/), separate from the 100 replayed runs, and the
ceilings are counted over logs/api/ only. The batch id and the custom-id map are kept in
logs/api/batches/<block>.json, so `collect` can run in a later process.
"""

from __future__ import annotations

import argparse
import json
import sys

from causal_edit import ROOT, load_config
from causal_edit.analysis import model_for
from causal_edit.batch import (
    BATCH_PRICE_FACTOR,
    BatchReplyEditor,
    FakeBatchClient,
    batch_requests,
    collect_replies,
)
from causal_edit.design import BLOCKS, build_tasks
from causal_edit.editors import LLMEditor, MockEditor
from causal_edit.harness import (
    STATUS_API_ERROR,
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


def setup(args):
    base = load_config()
    cfg = base["editor"] | base.get("api_rerun", {})
    config = base | {"editor": cfg}
    settings = EditorSettings(
        max_output_tokens=cfg["max_output_tokens"],
        time_limit_seconds=cfg["time_limit_seconds"],
        price_input_per_mtok=cfg["price_input_per_mtok"],
        price_output_per_mtok=cfg["price_output_per_mtok"],
        max_evaluations=cfg["max_evaluations"],
    )
    folder = ROOT / "logs" / ("mock/api" if args.mock else "api")
    log = CallLog(folder / f"{args.block}.jsonl")
    state_path = folder / "batches" / f"{args.block}.json"
    budget = (
        Budget(10**9, 1e9)
        if args.mock
        else Budget.from_logs(cfg["max_calls"], cfg["max_usd"], sorted(folder.glob("*.jsonl")))
    )
    return config, cfg, settings, log, state_path, budget


def pending_tasks(config, log, args):
    tasks = build_tasks(config, args.block, load_truths(config))
    done = {r["run_id"] for r in read_logs([log.path]) if r["status"] != STATUS_API_ERROR}
    pending = [t for t in tasks if t.run_id not in done]
    live_only = [t for t in pending if t.condition != "A"]
    if live_only:
        print(f"skipped {len(live_only)} condition-B attempts: they need a request per tool turn")
    return [t for t in pending if t.condition == "A"]


def inputs(config, task):
    scenario = get_scenario(task.scenario, config)
    params = model_for(config, scenario, task.target, task.seed, task.model_role)
    return params, covariate_sample(task.seed, config["data"]["m_covariates"])


def prompt_of(config, settings, task):
    params, x_sample = inputs(config, task)
    return build_prompt(
        params, x_sample, task.knowledge, task.condition, task.show_weights,
        settings.max_evaluations,
    )  # fmt: skip


def cmd_submit(args, client=None):
    config, cfg, settings, log, state_path, budget = setup(args)
    if state_path.exists() and not args.mock:
        sys.exit(f"Refused: a batch for {args.block} is already open ({state_path}); collect it.")
    pending = pending_tasks(config, log, args)
    prompts = {t.run_id: prompt_of(config, settings, t) for t in pending}
    worst = sum(
        BATCH_PRICE_FACTOR * settings.worst_case([{"role": "user", "content": p}])
        for p in prompts.values()
    )
    print(
        f"block {args.block}: {len(pending)} attempts | model {cfg['model']}, effort "
        f"{cfg['effort']} | worst case US$ {worst:.2f} at batch price | budget so far: "
        f"{budget.calls}/{budget.max_calls} calls, US$ {budget.usd:.2f}/{budget.max_usd:.2f}"
    )
    if args.dry_run or not pending:
        return None
    if not args.mock:
        if cfg["max_calls"] <= 0 or cfg["max_usd"] <= 0:
            sys.exit("Refused: set api_rerun.max_calls and api_rerun.max_usd (approved budget).")
        if not str(cfg["model"]).startswith("claude"):
            sys.exit(f"Refused: api_rerun.model must be a Claude model, not {cfg['model']!r}.")
    if budget.calls + len(pending) > budget.max_calls:
        sys.exit(f"Refused by the budget: {len(pending)} calls would pass {budget.max_calls}.")
    try:
        budget.authorize_request(worst)
    except BudgetExceeded as refusal:
        sys.exit(f"Refused by the budget before the call: {refusal}")

    requests, ids = batch_requests(prompts, cfg["model"], cfg["effort"], cfg["max_output_tokens"])
    if client is None:
        import anthropic

        client = anthropic.Anthropic(max_retries=0)
    batch = client.messages.batches.create(requests=requests)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({"batch_id": batch.id, "ids": ids}, indent=1))
    print(f"submitted batch {batch.id} ({len(requests)} requests); state in {state_path}")
    return client


def cmd_collect(args, client=None):
    config, cfg, settings, log, state_path, budget = setup(args)
    if not state_path.exists():
        sys.exit(f"No open batch for {args.block}.")
    state = json.loads(state_path.read_text())
    if client is None:
        import anthropic

        client = anthropic.Anthropic(max_retries=0)
    batch = client.messages.batches.retrieve(state["batch_id"])
    if batch.processing_status != "ended":
        sys.exit(f"batch {batch.id} is {batch.processing_status}: {batch.request_counts}")
    replies = collect_replies(client, state["batch_id"], state["ids"])
    live = (
        MockEditor(args.mock)
        if args.mock
        else LLMEditor(
            cfg["model"], cfg["effort"], cfg["max_output_tokens"], cfg["time_limit_seconds"]
        )
    )
    tasks = {t.run_id: t for t in pending_tasks(config, log, args)}
    for number, run_id in enumerate(sorted(replies), 1):
        if run_id not in tasks:
            continue  # already logged by an earlier collect
        task = tasks[run_id]
        params, x_sample = inputs(config, task)
        editor = BatchReplyEditor(
            replies[run_id], prompt_of(config, settings, task), live, cfg["model"],
            getattr(live, "settings", {}),
        )  # fmt: skip
        record = run_edit(task, params, x_sample, editor, budget, log, settings)
        implied = record["implied_after_edit"]
        print(
            f"[{number}/{len(replies)}] {run_id}: {record['status']}"
            f" | implied ATE {implied['average_effect'] if implied else '—'}"
            f" | tokens {record['input_tokens']:,} in, {record['output_tokens']:,} out"
            f" | US$ {record['cost_usd']:.3f} | total US$ {budget.usd:.2f}"
        )
    state_path.rename(state_path.with_suffix(".collected.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["submit", "collect"])
    parser.add_argument("--block", required=True, choices=BLOCKS)
    parser.add_argument("--mock", metavar="MODE", help="FakeBatchClient + MockEditor, no network")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.mock:  # the fake batch lives in memory, so submit and collect run together
        client = cmd_submit(args, FakeBatchClient(args.mock))
        if client is not None:
            cmd_collect(args, client)
    elif args.command == "submit":
        cmd_submit(args)
    else:
        cmd_collect(args)


if __name__ == "__main__":
    main()
