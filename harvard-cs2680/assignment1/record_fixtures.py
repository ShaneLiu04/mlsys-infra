"""Write fixtures/{basic,subagent,error}.jsonl for the replay backend.

With Claude Code installed, record real streams instead (they replace these files):
    claude -p "find the bug that makes the tests fail and fix it" --output-format stream-json \
        --verbose --dangerously-skip-permissions > fixtures/basic.jsonl
"""

import json
import tempfile
from pathlib import Path

from lens.mock_agent import MockAgent
from reset_demo import reset

HERE = Path(__file__).resolve().parent
PROMPTS = {
    "basic": "Find the bug that makes the tests fail and fix it",
    "subagent": "Use a subagent to survey this directory",
    "error": "Open the crash report and explain the error",
}


def main() -> None:
    out = HERE / "fixtures"
    out.mkdir(exist_ok=True)
    for name, prompt in PROMPTS.items():
        with tempfile.TemporaryDirectory() as tmp:
            work = reset(Path(tmp) / "minicsv")
            agent = MockAgent(str(work), pace_s=0)
            lines = []
            for ev in agent.run(prompt):
                ev = json.loads(json.dumps(ev).replace(str(work).replace("\\", "\\\\"), "/work/minicsv"))
                if ev.get("type") == "system":
                    ev["cwd"] = "/work/minicsv"
                ev["_delay_ms"] = 900 if ev["type"] == "user" else 450
                lines.append(json.dumps(ev, ensure_ascii=False))
            (out / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(name, len(lines), "events")


if __name__ == "__main__":
    main()
