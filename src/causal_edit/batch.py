"""Batch route: send the first request of every condition-A attempt through the Message
Batches API (half price), then replay each answer through the unchanged `run_edit`.

Only the first request goes in the batch. If an attempt needs a second request (the retry
after an unusable answer), `BatchReplyEditor` hands it to a live editor at full price, so
every attempt still follows exactly the protocol of the live route. Condition B needs a
request per tool turn and stays on the live route.

The client is passed in, so the tests use `FakeBatchClient` (built on MockEditor) and never
touch the network.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

from causal_edit.editors import MockEditor, reply_from_message, request_params
from causal_edit.harness import EditorAPIError

BATCH_PRICE_FACTOR = 0.5


def batch_requests(prompts: dict[str, str], model: str, effort: str, max_output_tokens: int):
    """One batch request per attempt, keyed by a custom id that maps back to the run id."""
    requests, ids = [], {}
    for number, (run_id, prompt) in enumerate(sorted(prompts.items())):
        custom_id = f"r{number:04d}"  # custom ids allow only [A-Za-z0-9_-]
        ids[custom_id] = run_id
        messages = [{"role": "user", "content": prompt}]
        requests.append(
            {
                "custom_id": custom_id,
                "params": request_params(model, effort, max_output_tokens, messages),
            }
        )
    return requests, ids


def collect_replies(client, batch_id: str, ids: dict[str, str]) -> dict[str, dict]:
    """run_id -> reply dict for a succeeded request, or {"error": ...} otherwise."""
    replies = {}
    for entry in client.messages.batches.results(batch_id):
        run_id = ids[entry.custom_id]
        result = entry.result
        if result.type == "succeeded":
            reply = reply_from_message(
                result.message, 0.0, request_id=f"{batch_id}/{entry.custom_id}"
            )
            reply["price_factor"] = BATCH_PRICE_FACTOR
            reply["route"] = "batch"
            replies[run_id] = reply
        else:
            error = getattr(result, "error", None)
            replies[run_id] = {"error": f"{result.type}: {error}"}
    return replies


class BatchReplyEditor:
    """Answers the first request with the batch reply; any later one goes to `live`."""

    billable = True

    def __init__(self, reply: dict, prompt: str, live, model: str, settings: dict):
        self.reply, self.prompt, self.live = reply, prompt, live
        self.model = model
        self.settings = settings | {"route": "message batches (first request), live (retry)"}
        self.used = False

    def complete(self, messages: list, tools: list | None = None) -> dict:
        if not self.used:
            self.used = True
            if messages != [{"role": "user", "content": self.prompt}]:
                raise EditorAPIError("batch reply does not match the prompt of this attempt")
            if "error" in self.reply:
                raise EditorAPIError(f"batch request failed: {self.reply['error']}")
            return self.reply
        if self.live is None:
            raise EditorAPIError("a second request is needed but no live editor is available")
        return self.live.complete(messages, tools)


# ----------------------------------------------------------------------------- test double


@dataclass
class _Block:
    type: str
    text: str

    def model_dump(self, mode="json", exclude_none=True):
        return {"type": self.type, "text": self.text}


class FakeBatchClient:
    """Mimics `client.messages.batches` with MockEditor answers. No network, no cost."""

    def __init__(self, mode: str = "empty", input_tokens: int = 1000, output_tokens: int = 8000):
        self.mode, self.tokens = mode, (input_tokens, output_tokens)
        self.batches: dict[str, list] = {}
        self.messages = SimpleNamespace(batches=self)

    def create(self, requests: list[dict]):
        batch_id = f"msgbatch_fake{len(self.batches)}"
        json.dumps(requests)  # the real API needs JSON-serializable bodies
        self.batches[batch_id] = requests
        return SimpleNamespace(id=batch_id, processing_status="in_progress")

    def retrieve(self, batch_id: str):
        n = len(self.batches[batch_id])
        counts = SimpleNamespace(processing=0, succeeded=n, errored=0, canceled=0, expired=0)
        return SimpleNamespace(id=batch_id, processing_status="ended", request_counts=counts)

    def results(self, batch_id: str):
        for request in self.batches[batch_id]:
            params = request["params"]
            mock = MockEditor(self.mode).complete(params["messages"])
            message = SimpleNamespace(
                content=[_Block(b["type"], b.get("text", "")) for b in mock["content"]],
                stop_reason=mock["stop_reason"],
                stop_details=None,
                model=params["model"],
                usage=SimpleNamespace(input_tokens=self.tokens[0], output_tokens=self.tokens[1]),
            )
            result = SimpleNamespace(type="succeeded", message=message)
            yield SimpleNamespace(custom_id=request["custom_id"], result=result)
