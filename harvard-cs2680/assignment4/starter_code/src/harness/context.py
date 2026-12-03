"""Conversation state: the message list the harness resends every turn, and how it is kept small.

Messages are only ever appended until the prompt passes `compact_at` tokens, so the server's
prefix cache stays warm. Compaction then elides old tool outputs in one sweep (pairing is kept:
every tool call still has exactly one result message), and only if that is not enough does it
shorten old assistant text too.
"""

from __future__ import annotations

import json


def approx_tokens(obj) -> int:
    return len(json.dumps(obj, ensure_ascii=False)) // 3


class Conversation:
    def __init__(self, system: str, user: str, compact_at: int = 90_000, keep_recent: int = 8):
        self.messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.compact_at = compact_at
        self.keep_recent = keep_recent
        self.last_prompt_tokens = 0
        self.compactions = 0
        self._base = 0  # messages counted by last_prompt_tokens

    def add_assistant(self, content: str, tool_calls: list) -> dict:
        msg = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": c.arguments}} for c in tool_calls]
        self.messages.append(msg)
        return msg

    def add_tool(self, call_id: str, name: str, text: str) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": text})

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def observe_usage(self, prompt_tokens: int | None) -> None:
        if prompt_tokens:
            self.last_prompt_tokens = prompt_tokens
            self._base = len(self.messages)

    def estimate(self) -> int:
        tail = self.messages[self._base:] if self.last_prompt_tokens else self.messages
        return self.last_prompt_tokens + approx_tokens(tail)

    def needs_compaction(self) -> bool:
        return self.estimate() > self.compact_at

    def compact(self, aggressive: bool = False) -> int:
        """Elide old tool outputs (and, if aggressive, old assistant prose). Returns characters saved."""
        tool_idx = [i for i, m in enumerate(self.messages) if m["role"] == "tool"]
        keep = set(tool_idx[-self.keep_recent:]) if not aggressive else set(tool_idx[-max(2, self.keep_recent // 3):])
        saved = 0
        for i in tool_idx:
            m = self.messages[i]
            if i in keep or len(m["content"]) <= 400:
                continue
            head = m["content"][:200].rstrip()
            stub = f"{head}\n[... older {m.get('name', 'tool')} output elided ({len(m['content'])} chars); re-run it if you need it]"
            saved += len(m["content"]) - len(stub)
            m["content"] = stub
        if aggressive:
            asst = [i for i, m in enumerate(self.messages) if m["role"] == "assistant"][:-4]
            for i in asst:
                m = self.messages[i]
                if len(m.get("content") or "") > 600:
                    saved += len(m["content"]) - 600
                    m["content"] = m["content"][:600] + " [...]"
                for tc in m.get("tool_calls", []):
                    a = tc["function"]["arguments"]
                    if len(a) > 2000:  # a big write_file: the file itself is the record now
                        try:
                            obj = json.loads(a)
                            for k, v in obj.items():
                                if isinstance(v, str) and len(v) > 500:
                                    obj[k] = v[:300] + f" [... {len(v)} chars elided]"
                            tc["function"]["arguments"] = json.dumps(obj)
                            saved += len(a) - len(tc["function"]["arguments"])
                        except json.JSONDecodeError:
                            pass
        self.compactions += 1
        self.last_prompt_tokens = 0
        self._base = 0
        return saved
