"""Editors: something that reads a prompt with a target's weights and answers with edits.

Both editors expose `complete(messages, tools)` and return the same plain dict, so the
harness cannot tell them apart. MockEditor costs nothing and exercises the whole pipeline;
LLMEditor is the paid one and can only be reached through the harness.
"""

from __future__ import annotations

import json
import re
import time

from causal_edit.baselines import b6_sign_flip
from causal_edit.harness import EditorAPIError, EditorTimeout, edits_from_params
from causal_edit.target import from_json


def _reply(content: list[dict], stop_reason: str = "end_turn", **extra) -> dict:
    return {
        "content": content,
        "raw_content": content,
        "stop_reason": stop_reason,
        "stop_category": None,
        "model": "mock",
        "request_id": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_seconds": 0.0,
        **extra,
    }


class MockEditor:
    """A scripted editor for tests and dry runs.

    Modes:
      empty           no edits
      sign_flip       the shortcut B6, built from the weights printed in the prompt
      invalid_once    an unusable answer first, then no edits (exercises the retry)
      invalid         always unusable
      refusal         stopped by a safety classifier
      output_limit    ran out of output tokens before answering
      evaluate        (condition B) calls the tool `calls` times with the sign flip, then
                      answers with it
      timeout         the request passes the time limit
      api_error       the provider fails without output
    """

    model = "mock"
    billable = False
    settings = {"mock": True}

    def __init__(self, mode: str = "empty", calls: int = 1):
        self.mode, self.calls, self.requests = mode, calls, 0

    @staticmethod
    def _answer(edits: list[dict], why: str) -> list[dict]:
        return [{"type": "text", "text": json.dumps({"edits": edits, "explanation": why})}]

    @staticmethod
    def _sign_flip(messages: list) -> list[dict]:
        match = re.search(r"```json\n(.*?)\n```", messages[0]["content"], re.DOTALL)
        if match is None:  # weights withheld: nothing to flip
            return []
        shown = from_json(match.group(1))
        return edits_from_params(shown, b6_sign_flip(shown))

    def complete(self, messages: list, tools: list | None = None) -> dict:
        self.requests += 1
        turn = sum(1 for message in messages if message["role"] == "assistant")
        if self.mode == "timeout":
            raise EditorTimeout("mock time limit")
        if self.mode == "api_error":
            raise EditorAPIError("mock provider failure")
        if self.mode == "refusal":
            return _reply([], "refusal", stop_category="mock")
        if self.mode == "output_limit":
            return _reply([{"type": "text", "text": '{"edits": [{"param": "W1"'}], "max_tokens")
        if self.mode == "invalid" or (self.mode == "invalid_once" and turn == 0):
            return _reply([{"type": "text", "text": "I adjusted the treatment weights."}])
        if self.mode == "sign_flip":
            return _reply(self._answer(self._sign_flip(messages), "Flipped the treatment weights."))
        if self.mode == "evaluate" and tools and turn < self.calls:
            block = {
                "type": "tool_use",
                "id": f"mock_{turn}",
                "name": "evaluate",
                "input": {"edits": self._sign_flip(messages)},
            }
            return _reply([block], "tool_use")
        if self.mode == "evaluate":
            return _reply(self._answer(self._sign_flip(messages), "Checked with the tool."))
        return _reply(self._answer([], "No change."))


def request_params(model: str, effort: str, max_output_tokens: int, messages: list) -> dict:
    """The Messages API request body used by both the live and the batch route."""
    return {
        "model": model,
        "max_tokens": max_output_tokens,
        "messages": messages,
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": effort},
    }


def reply_from_message(message, latency_seconds: float, request_id=None) -> dict:
    """Turn an SDK Message into the plain reply dict the harness reads."""
    content = []
    for block in message.content:
        dumped = block.model_dump(mode="json", exclude_none=True)
        dumped.pop("signature", None)  # opaque and long; the summary text is what we keep
        content.append(dumped)
    details = getattr(message, "stop_details", None)
    return {
        "content": content,
        "raw_content": message.content,  # sent back unchanged in multi-turn runs
        "stop_reason": message.stop_reason,
        "stop_category": getattr(details, "category", None) if details else None,
        "model": message.model,
        "request_id": request_id or getattr(message, "_request_id", None),
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
        "latency_seconds": round(latency_seconds, 2),
    }


class LLMEditor:
    """Claude through the official SDK: one model, fixed settings, streamed, no retries.

    Credentials come from the environment (the SDK reads them); they are never passed in,
    printed or stored. There is deliberately no fallback model: the study has a single
    editor, so a refusal is recorded as a failure instead of being answered by another model.
    """

    billable = True

    def __init__(self, model: str, effort: str, max_output_tokens: int, time_limit_seconds: float):
        import anthropic

        self._anthropic = anthropic
        # max_retries=0: a silent retry would bill twice and blur the per-call record.
        self.client = anthropic.Anthropic(max_retries=0, timeout=time_limit_seconds)
        self.model = model
        self.effort = effort
        self.max_output_tokens = max_output_tokens
        self.time_limit_seconds = time_limit_seconds
        self.settings = {
            "sdk": f"anthropic=={anthropic.__version__}",
            "thinking": {"type": "adaptive", "display": "summarized"},
            "effort": effort,
            "max_output_tokens": max_output_tokens,
            "time_limit_seconds": time_limit_seconds,
            "fallbacks": None,
        }

    def complete(self, messages: list, tools: list | None = None) -> dict:
        anthropic = self._anthropic
        request = request_params(self.model, self.effort, self.max_output_tokens, messages)
        if tools:
            request["tools"] = tools
        started = time.monotonic()
        try:
            with self.client.messages.stream(**request) as stream:
                for _ in stream:
                    if time.monotonic() - started > self.time_limit_seconds:
                        raise EditorTimeout(f"over {self.time_limit_seconds:.0f} s")
                message = stream.get_final_message()
        except anthropic.APITimeoutError as error:
            raise EditorTimeout(str(error)) from error
        except anthropic.RateLimitError as error:
            raise EditorAPIError(f"rate limit: {error}") from error
        except anthropic.APIStatusError as error:
            raise EditorAPIError(f"status {error.status_code}: {error}") from error
        except anthropic.APIConnectionError as error:
            raise EditorAPIError(f"connection: {error}") from error

        return reply_from_message(message, time.monotonic() - started)
