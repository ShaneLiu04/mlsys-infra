#!/usr/bin/env python3
"""Mads-Lens server: drives a headless coding agent and streams its events to the browser.

Backends (choose with --backend):
  claude  spawns `claude -p ... --output-format stream-json --verbose` in the chosen directory
  replay  plays a recorded events.jsonl back with its original pacing (or --replay-speed)
  mock    a deterministic stand-in that emits Claude Code-shaped events from real file reads and
          test runs in the working directory; for demos on a machine without Claude Code

The browser talks to four routes:
  POST /api/runs                 {prompt, cwd, session_id?}  -> {run_id}
  GET  /api/runs/<id>/events     Server-Sent Events, one per agent event, resumable by index
  POST /api/runs/<id>/stop       terminates the agent process
  GET  /api/runs                 the runs this server has seen, newest last
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
sys.path.insert(0, str(HERE))

from lens.mock_agent import MockAgent  # noqa: E402
from lens.git_diff import workdir_diff  # noqa: E402


@dataclass
class Run:
    run_id: str
    prompt: str
    cwd: str
    resume: str | None
    status: str = "running"          # running | finished | failed | stopped
    error: str | None = None
    session_id: str | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    events: list = field(default_factory=list)
    cond: threading.Condition = field(default_factory=threading.Condition)
    proc: subprocess.Popen | None = None
    stop_flag: threading.Event = field(default_factory=threading.Event)

    def push(self, event: dict) -> None:
        with self.cond:
            if event.get("session_id") and not self.session_id:
                self.session_id = event["session_id"]
            self.events.append(event)
            self.cond.notify_all()

    def finish(self, status: str, error: str | None = None) -> None:
        with self.cond:
            if self.ended is not None:
                return
            self.status, self.error, self.ended = status, error, time.time()
            self.events.append({"type": "lens", "subtype": "run_end", "status": status, "error": error,
                                "wall_ms": int((self.ended - self.started) * 1000)})
            self.cond.notify_all()

    def summary(self) -> dict:
        return {"run_id": self.run_id, "prompt": self.prompt, "cwd": self.cwd, "resume": self.resume,
                "status": self.status, "error": self.error, "session_id": self.session_id,
                "started": self.started, "ended": self.ended, "n_events": len(self.events)}


class Lens:
    def __init__(self, backend: str, replay_files: list[str], replay_speed: float,
                 claude_bin: str, extra_args: list[str], default_cwd: str):
        self.backend = backend
        self.replay_files = replay_files
        self.replay_speed = replay_speed
        self.claude_bin = claude_bin
        self.extra_args = extra_args
        self.default_cwd = default_cwd
        self.runs: dict[str, Run] = {}
        self.lock = threading.Lock()
        self.mock_sessions: dict[str, list[str]] = {}
        self.mock_pace = 0.35

    # -- run lifecycle -------------------------------------------------------
    def start(self, prompt: str, cwd: str, resume: str | None) -> Run:
        run = Run(run_id=uuid.uuid4().hex[:12], prompt=prompt, cwd=cwd, resume=resume)
        with self.lock:
            self.runs[run.run_id] = run
        target = {"claude": self._run_claude, "replay": self._run_replay, "mock": self._run_mock}[self.backend]
        threading.Thread(target=self._guard, args=(target, run), daemon=True).start()
        return run

    def _guard(self, target, run: Run) -> None:
        try:
            target(run)
        except Exception as exc:  # a backend bug must still end the run visibly
            run.push({"type": "lens", "subtype": "stderr", "text": f"{type(exc).__name__}: {exc}"})
            run.finish("failed", f"{type(exc).__name__}: {exc}")

    def _check_cwd(self, run: Run) -> bool:
        if not run.cwd or not os.path.isdir(run.cwd):
            run.finish("failed", f"working directory does not exist: {run.cwd!r}")
            return False
        return True

    def _run_claude(self, run: Run) -> None:
        if not self._check_cwd(run):
            return
        exe = shutil.which(self.claude_bin)
        if exe is None:
            run.finish("failed", f"cannot find `{self.claude_bin}` on PATH; start with --backend mock or replay")
            return
        cmd = [exe, "-p", run.prompt, "--output-format", "stream-json", "--verbose", *self.extra_args]
        if run.resume:
            cmd += ["--resume", run.resume]
        env = dict(os.environ)
        env.pop("ANTHROPIC_API_KEY", None)  # an exported key would silently bill an API account
        run.proc = subprocess.Popen(cmd, cwd=run.cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    stdin=subprocess.DEVNULL, env=env, text=True, encoding="utf-8",
                                    errors="replace", bufsize=1)
        stderr_tail: list[str] = []

        def drain_stderr():
            for line in run.proc.stderr:
                stderr_tail.append(line)
                del stderr_tail[:-40]
                run.push({"type": "lens", "subtype": "stderr", "text": line.rstrip("\n")})

        t = threading.Thread(target=drain_stderr, daemon=True)
        t.start()
        saw_result = None
        for line in run.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                run.push({"type": "lens", "subtype": "stdout", "text": line})
                continue
            run.push(ev)
            if ev.get("type") == "result":
                saw_result = ev
        rc = run.proc.wait()
        t.join(timeout=2)
        self._finish_from_result(run, saw_result, rc, "".join(stderr_tail[-5:]).strip())

    def _finish_from_result(self, run: Run, result: dict | None, rc: int | None, stderr: str) -> None:
        if run.stop_flag.is_set():
            run.finish("stopped", "stopped by the user")
        elif result is None:
            run.finish("failed", f"agent exited with code {rc} before its result event" + (f": {stderr}" if stderr else ""))
        elif result.get("is_error") or result.get("subtype") != "success":
            run.finish("failed", result.get("result") or result.get("subtype") or "agent reported an error")
        else:
            run.finish("finished")

    def _run_replay(self, run: Run) -> None:
        # The replay file is picked by a keyword in the prompt, so one server replays several recordings.
        path = self.replay_files[0]
        for f in self.replay_files:
            if Path(f).stem.lower() in run.prompt.lower():
                path = f
        if "bad-dir" in run.prompt or not os.path.isdir(run.cwd or ""):
            if not self._check_cwd(run):
                return
        events = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        result = None
        for ev in events:
            if run.stop_flag.is_set():
                break
            delay = ev.pop("_delay_ms", 250) / 1000.0 / max(self.replay_speed, 1e-3)
            time.sleep(min(delay, 5.0))
            run.push(ev)
            if ev.get("type") == "result":
                result = ev
        self._finish_from_result(run, result, 0, "")

    def _run_mock(self, run: Run) -> None:
        if not self._check_cwd(run):
            return
        agent = MockAgent(run.cwd, history=self.mock_sessions.setdefault(run.resume or "", []), pace_s=self.mock_pace)
        result = None
        for ev in agent.run(run.prompt, session_id=run.resume, stop=run.stop_flag):
            run.push(ev)
            if ev.get("type") == "result":
                result = ev
        if run.session_id:
            self.mock_sessions[run.session_id] = agent.history
        self._finish_from_result(run, result, 0, "")

    def stop(self, run: Run) -> None:
        run.stop_flag.set()
        if run.proc and run.proc.poll() is None:
            run.proc.terminate()
            try:
                run.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                run.proc.kill()


def make_handler(lens: Lens, token: str | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "mads-lens/1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[lens] " + (fmt % args) + "\n")

        def _authorized(self) -> bool:
            if not token:
                return True
            q = parse_qs(urlparse(self.path).query)
            got = self.headers.get("X-Lens-Token") or (q.get("token") or [None])[0]
            cookie = self.headers.get("Cookie") or ""
            if f"lens_token={token}" in cookie:
                return True
            return got is not None and secrets.compare_digest(got, token)

        def _json(self, code: int, payload) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if not self._authorized():
                return self._json(401, {"error": "missing or wrong access token"})
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            if url.path == "/api/config":
                return self._json(200, {"backend": lens.backend, "default_cwd": lens.default_cwd})
            if url.path == "/api/runs":
                return self._json(200, [r.summary() for r in lens.runs.values()])
            if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "events":
                run = lens.runs.get(parts[2])
                if run is None:
                    return self._json(404, {"error": "no such run"})
                return self._stream(run, url)
            if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "diff":
                run = lens.runs.get(parts[2])
                if run is None:
                    return self._json(404, {"error": "no such run"})
                return self._json(200, {"diff": workdir_diff(run.cwd)})
            return self._static(url.path)

        def _stream(self, run: Run, url) -> None:
            q = parse_qs(url.query)
            start = int((q.get("from") or [self.headers.get("Last-Event-ID") or 0])[0] or 0)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            i = start
            try:
                while True:
                    with run.cond:
                        while i >= len(run.events) and run.ended is None:
                            run.cond.wait(timeout=15)
                            if i >= len(run.events) and run.ended is None:
                                break  # heartbeat
                        batch = run.events[i:]
                        ended = run.ended is not None
                    if not batch:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        if ended:
                            return
                        continue
                    for ev in batch:
                        data = json.dumps(ev, ensure_ascii=False)
                        self.wfile.write(f"id: {i + 1}\ndata: {data}\n\n".encode())
                        i += 1
                    self.wfile.flush()
                    if ended and i >= len(run.events):
                        self.wfile.write(b"event: eof\ndata: {}\n\n")
                        self.wfile.flush()
                        return
            except (BrokenPipeError, ConnectionResetError):
                return

        def _static(self, path: str) -> None:
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (STATIC / rel).resolve()
            if STATIC not in target.parents or not target.is_file():
                return self._json(404, {"error": "not found"})
            body = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", (mimetypes.guess_type(target.name)[0] or "text/plain") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if token:
                self.send_header("Set-Cookie", f"lens_token={token}; HttpOnly; SameSite=Strict; Path=/")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if not self._authorized():
                return self._json(401, {"error": "missing or wrong access token"})
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            try:
                body = self._body()
            except json.JSONDecodeError as exc:
                return self._json(400, {"error": f"bad JSON: {exc}"})
            if parts == ["api", "runs"]:
                prompt = (body.get("prompt") or "").strip()
                if not prompt:
                    return self._json(400, {"error": "empty prompt"})
                cwd = os.path.expanduser((body.get("cwd") or lens.default_cwd).strip())
                run = lens.start(prompt, cwd, body.get("session_id") or None)
                return self._json(200, {"run_id": run.run_id})
            if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "stop":
                run = lens.runs.get(parts[2])
                if run is None:
                    return self._json(404, {"error": "no such run"})
                lens.stop(run)
                return self._json(200, {"ok": True})
            return self._json(404, {"error": "unknown route"})

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["claude", "replay", "mock"], default="claude")
    ap.add_argument("--replay", nargs="*", default=[str(HERE / "fixtures" / "basic.jsonl"),
                                                    str(HERE / "fixtures" / "subagent.jsonl"),
                                                    str(HERE / "fixtures" / "error.jsonl")])
    ap.add_argument("--replay-speed", type=float, default=1.0)
    ap.add_argument("--mock-pace", type=float, default=0.35, help="seconds per mock step")
    ap.add_argument("--claude-bin", default="claude")
    ap.add_argument("--permission", default="--dangerously-skip-permissions",
                    help="extra flag(s) for claude, e.g. '--allowedTools Edit Bash(pytest:*)'")
    ap.add_argument("--cwd", default=str(HERE / "scratch" / "minicsv"),
                    help="default working directory (the demo project is reset into it when missing)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=os.environ.get("LENS_TOKEN"),
                    help="require this access token (use when binding to a non-loopback address)")
    args = ap.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        ap.error("binding to a public address needs --token (or LENS_TOKEN)")
    if args.cwd == str(HERE / "scratch" / "minicsv") and not os.path.isdir(args.cwd):
        from reset_demo import reset
        reset(Path(args.cwd))
    lens = Lens(args.backend, args.replay, args.replay_speed, args.claude_bin, args.permission.split(), args.cwd)
    lens.mock_pace = args.mock_pace
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(lens, args.token))
    srv.daemon_threads = True
    url = f"http://{args.host}:{args.port}/" + (f"?token={args.token}" if args.token else "")
    print(f"Mads-Lens ({args.backend}) on {url}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
