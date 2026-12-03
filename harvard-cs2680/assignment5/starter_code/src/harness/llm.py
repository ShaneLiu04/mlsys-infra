"""One chat-completions call with retries, usage logging and tolerant tool-call parsing."""

from __future__ import annotations

import json
import random
import re
import time
import uuid
from dataclasses import dataclass, field


class ContextOverflow(Exception):
    """The request no longer fits the model's context window."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text, as the model produced it


@dataclass
class Reply:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None


# Qwen's tool-call markup, for when the server's parser leaves it in the content.
_XML_CALL = re.compile(r"<tool_call>\s*<function=([\w.-]+)>(.*?)</function>\s*</tool_call>", re.S)
_XML_PARAM = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.S)
_JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def salvage_tool_calls(content: str) -> tuple[str, list[ToolCall]]:
    calls = []
    for m in _XML_CALL.finditer(content or ""):
        args = {k: v for k, v in _XML_PARAM.findall(m.group(2))}
        for k, v in list(args.items()):
            if v.strip() in ("true", "false") or re.fullmatch(r"-?\d+", v.strip()):
                args[k] = json.loads(v.strip())
        calls.append(ToolCall("call_" + uuid.uuid4().hex[:12], m.group(1), json.dumps(args)))
    if not calls:
        for m in _JSON_CALL.finditer(content or ""):
            try:
                obj = json.loads(m.group(1))
                calls.append(ToolCall("call_" + uuid.uuid4().hex[:12], obj["name"],
                                      json.dumps(obj.get("arguments", {}))))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    if calls:
        content = _JSON_CALL.sub("", _XML_CALL.sub("", content)).strip()
    return content, calls


def _is_overflow(exc) -> bool:
    msg = str(exc).lower()
    return any(s in msg for s in ("maximum context length", "context length", "too many tokens",
                                  "prompt is too long", "input is too long", "exceeds the max"))


def _retryable(exc) -> bool:
    name = type(exc).__name__
    if name in ("APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError",
                "ConnectionError", "TimeoutError", "RemoteDisconnected"):
        return True
    status = getattr(exc, "status_code", None)
    return status is not None and (status >= 500 or status in (408, 409, 429))


class LLM:
    def __init__(self, client, model: str, logger, *, temperature: float | None = 0.6, top_p: float | None = 0.95,
                 max_tokens: int | None = 16384, extra_body: dict | None = None, max_retries: int = 8,
                 max_backoff_s: float = 60.0, sleep=time.sleep, on_usage=None, gate=None):
        self.on_usage = on_usage  # on_usage(model, prompt_tokens, cached_tokens, completion_tokens): the run's cost meter
        self.gate = gate          # a semaphore shared by all tasks: at most N requests in flight to the server
        self.client = client
        self.model = model
        self.logger = logger
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        self.max_retries = max_retries
        self.max_backoff_s = max_backoff_s
        self.sleep = sleep
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat(self, messages: list, tools: list | None, iteration: int, model: str | None = None) -> Reply:
        model = model or self.model
        kw = {"model": model, "messages": messages}
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        for k in ("temperature", "top_p", "max_tokens"):
            if getattr(self, k) is not None:
                kw[k] = getattr(self, k)
        if self.extra_body:
            kw["extra_body"] = self.extra_body
        attempt = 0
        while True:
            try:
                if self.gate is not None:
                    with self.gate:
                        resp = self.client.chat.completions.create(**kw)
                else:
                    resp = self.client.chat.completions.create(**kw)
                break
            except Exception as exc:  # noqa: BLE001 - classified below
                if _is_overflow(exc):
                    raise ContextOverflow(str(exc)) from exc
                status = getattr(exc, "status_code", None)
                if status == 400 and "max_tokens" in str(exc).lower() and kw.get("max_tokens"):
                    kw["max_tokens"] = max(1024, kw["max_tokens"] // 2)  # the window cannot hold that many new tokens
                    continue
                unsupported = [k for k in ("temperature", "top_p") if k in kw and k in str(exc).lower()]
                if status == 400 and unsupported:
                    for k in unsupported:  # some models accept only their default sampling
                        kw.pop(k)
                        setattr(self, k, None)
                    continue
                if not _retryable(exc) or attempt >= self.max_retries:
                    raise
                backoff = min(self.max_backoff_s, 2 ** attempt) * (0.75 + random.random() / 2)
                self.logger.api_retry(iteration, f"{type(exc).__name__}: {str(exc)[:300]}", round(backoff, 2))
                self.sleep(backoff)
                attempt += 1
        usage = getattr(resp, "usage", None)
        p = getattr(usage, "prompt_tokens", None)
        c = getattr(usage, "completion_tokens", None)
        t = getattr(usage, "total_tokens", None)
        self.logger.api_request(iteration, p, c, t, model)
        self.calls += 1
        self.prompt_tokens += p or 0
        self.completion_tokens += c or 0
        choice = resp.choices[0]
        msg = choice.message
        reply = Reply(content=msg.content or "", finish_reason=choice.finish_reason, prompt_tokens=p,
                      completion_tokens=c, total_tokens=t)
        details = getattr(usage, "prompt_tokens_details", None)
        reply.cached_tokens = getattr(details, "cached_tokens", None) if details else None
        if self.on_usage:
            self.on_usage(model, p or 0, reply.cached_tokens or 0, c or 0)
        reply.reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
        for tc in getattr(msg, "tool_calls", None) or []:
            fn = tc.function
            reply.tool_calls.append(ToolCall(tc.id or "call_" + uuid.uuid4().hex[:12], fn.name, fn.arguments or "{}"))
        if not reply.tool_calls:
            reply.content, reply.tool_calls = salvage_tool_calls(reply.content)
        return reply
