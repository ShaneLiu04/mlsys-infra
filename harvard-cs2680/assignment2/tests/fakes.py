"""A fake OpenAI client: each scripted step returns content and/or tool calls, in order."""

import json
from types import SimpleNamespace as NS


def call(_tool, **args):
    return ("call", _tool, args)


def raw_call(name, raw):
    return ("raw", name, raw)


class FakeCompletions:
    def __init__(self, steps):
        self.steps = list(steps)
        self.requests = []
        self.n = 0

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"])))
        step = self.steps.pop(0) if self.steps else "I am finished."
        if isinstance(step, Exception):
            raise step
        if callable(step):
            step = step(kw["messages"])
        content, calls = "", []
        items = step if isinstance(step, list) else [step]
        for it in items:
            if isinstance(it, str):
                content = it
            else:
                kind, name, args = it
                self.n += 1
                calls.append(NS(id=f"call_{self.n}", type="function",
                                function=NS(name=name, arguments=args if kind == "raw" else json.dumps(args))))
        prompt = sum(len(json.dumps(m)) for m in kw["messages"]) // 4
        return NS(choices=[NS(message=NS(content=content, tool_calls=calls or None, reasoning_content=None),
                              finish_reason="tool_calls" if calls else "stop")],
                  usage=NS(prompt_tokens=prompt, completion_tokens=20, total_tokens=prompt + 20,
                           prompt_tokens_details=None))


class FakeClient:
    def __init__(self, steps):
        self.chat = NS(completions=FakeCompletions(steps))


class APIConnectionError(Exception):
    """Same class name as openai's, which is what the retry logic keys on."""


class ListLogger:
    def __init__(self):
        self.events = []

    def __getattr__(self, name):
        return lambda *a, **k: self.events.append((name, a))
