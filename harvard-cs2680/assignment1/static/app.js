"use strict";
// Mads-Lens frontend: renders Claude Code's stream-json events as a live, nested trajectory.

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => window.Markdown.escape(String(s ?? ""));
const PREVIEW_LINES = 12;
const PREVIEW_CHARS = 2400;

const state = {
  session: null,       // the session id the next prompt resumes
  runs: new Map(),     // run_id -> RunView
  order: [],
  active: null,        // run_id still running
  follow: true,
  config: {},
};

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined) el.append(kid.nodeType ? kid : document.createTextNode(kid));
  return el;
}

function fmtMs(ms) {
  if (ms == null) return "–";
  if (ms < 1000) return `${ms} ms`;
  const s = ms / 1000;
  return s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} m ${Math.round(s % 60)} s`;
}

function shortPath(p) {
  if (!p) return "";
  const cwd = $("#cwd").value.replace(/\\/g, "/").replace(/\/$/, "");
  const n = String(p).replace(/\\/g, "/");
  return cwd && n.startsWith(cwd + "/") ? n.slice(cwd.length + 1) : n;
}

// -- what to show for each tool ------------------------------------------------------------------
function toolSummary(name, input = {}) {
  switch (name) {
    case "Bash": return input.description ? `${input.description} — ${input.command}` : input.command;
    case "Read": return shortPath(input.file_path) + (input.offset ? ` @${input.offset}` : "");
    case "Edit": case "MultiEdit": case "Write": case "NotebookEdit": return shortPath(input.file_path || input.notebook_path);
    case "Glob": return input.pattern + (input.path ? ` in ${shortPath(input.path)}` : "");
    case "Grep": return `/${input.pattern}/` + (input.path ? ` in ${shortPath(input.path)}` : "");
    case "Task": case "Agent": return `${input.description || "subagent"}${input.subagent_type ? ` (${input.subagent_type})` : ""}`;
    case "TodoWrite": return `${(input.todos || []).length} todos`;
    case "WebFetch": case "WebSearch": return input.url || input.query;
    default: { const s = JSON.stringify(input); return s.length > 120 ? s.slice(0, 117) + "…" : s; }
  }
}

function diffBlock(oldS, newS) {
  const pre = h("pre", { class: "diff" });
  for (const l of String(oldS ?? "").split("\n")) pre.append(h("span", { class: "del" }, "- " + l + "\n"));
  for (const l of String(newS ?? "").split("\n")) pre.append(h("span", { class: "add" }, "+ " + l + "\n"));
  return pre;
}

function toolInputView(name, input = {}) {
  if (name === "Bash") return h("pre", { class: "code cmd" }, "$ " + (input.command || ""));
  if (name === "Edit") return diffBlock(input.old_string, input.new_string);
  if (name === "MultiEdit") return h("div", {}, (input.edits || []).map((e) => diffBlock(e.old_string, e.new_string)));
  if (name === "Write") return foldable(String(input.content || ""), "add-all");
  if (name === "Task" || name === "Agent") return h("div", { class: "md subprompt", html: window.Markdown.render(input.prompt || "") });
  if (name === "TodoWrite") {
    return h("ul", { class: "todos" }, (input.todos || []).map((t) =>
      h("li", { class: `todo ${t.status}` }, (t.status === "completed" ? "☑ " : t.status === "in_progress" ? "◐ " : "☐ ") + (t.content || t.activeForm || ""))));
  }
  if (name === "Read" || name === "Glob" || name === "Grep") return null;
  return h("pre", { class: "code" }, JSON.stringify(input, null, 2));
}

function resultText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content.map((c) => c.type === "text" ? c.text : c.type === "image" ? "[image]" : JSON.stringify(c)).join("\n");
  }
  return content == null ? "" : JSON.stringify(content, null, 2);
}

// Long output is folded: the first lines, a count of what is hidden, and a toggle.
function foldable(text, cls = "") {
  const lines = text.split("\n");
  const wrap = h("div", { class: "fold" });
  const pre = h("pre", { class: `out ${cls}` });
  const long = lines.length > PREVIEW_LINES || text.length > PREVIEW_CHARS;
  const preview = long ? lines.slice(0, PREVIEW_LINES).join("\n").slice(0, PREVIEW_CHARS) : text;
  pre.textContent = preview || "(empty)";
  wrap.append(pre);
  if (long) {
    const hidden = Math.max(lines.length - PREVIEW_LINES, 0);
    const btn = h("button", { class: "link" }, `show all ${lines.length} lines (${hidden} hidden, ${(text.length / 1024).toFixed(1)} KB)`);
    let open = false;
    btn.onclick = () => {
      open = !open;
      pre.textContent = open ? text : preview;
      btn.textContent = open ? "collapse" : `show all ${lines.length} lines (${hidden} hidden, ${(text.length / 1024).toFixed(1)} KB)`;
    };
    wrap.append(btn);
  }
  return wrap;
}

// -- one run -------------------------------------------------------------------------------------
class RunView {
  constructor(summary, index) {
    this.id = summary.run_id;
    this.index = index;
    this.prompt = summary.prompt;
    this.resumed = !!summary.resume;
    this.tools = new Map();
    this.status = "running";
    this.startedAt = summary.started ? summary.started * 1000 : Date.now();
    this.seen = 0;
    this.render();
  }

  render() {
    this.statusEl = h("span", { class: "pill running" }, "running");
    this.timerEl = h("span", { class: "timer" }, "0.0 s");
    this.sessionEl = h("code", { class: "sid" }, "");
    this.list = h("div", { class: "events" });
    this.numbers = h("div", { class: "numbers hidden" });
    this.errorEl = h("div", { class: "run-error hidden" });
    this.stderr = h("details", { class: "stderr hidden" }, h("summary", {}, "agent stderr"), h("pre", {}));
    this.el = h("section", { class: "run", id: `run-${this.id}` },
      h("div", { class: "run-head" },
        h("span", { class: "run-no" }, `#${this.index}`),
        h("div", { class: "user-prompt" }, this.prompt),
        h("div", { class: "run-meta" }, this.statusEl, this.timerEl, this.resumed ? h("span", { class: "tag" }, "resumed") : null, this.sessionEl)),
      this.list, this.errorEl, this.numbers, this.stderr);
    $("#runs").append(this.el);
    this.outline = h("div", { class: "o-run" });
    this.outlineHead = h("a", { class: "o-head", href: `#run-${this.id}`, onclick: (e) => { e.preventDefault(); reveal(this.el); } },
      h("span", { class: "dot running" }), `#${this.index} ${this.prompt.slice(0, 40)}`);
    this.outline.append(this.outlineHead, h("div", { class: "o-items" }));
    $("#outlineList").append(this.outline);
    this.tick = setInterval(() => { this.timerEl.textContent = fmtMs(Date.now() - this.startedAt); }, 100);
  }

  container(parent) {
    if (parent && this.tools.has(parent)) return this.tools.get(parent).children;
    return this.list;
  }

  outlineContainer(parent) {
    if (parent && this.tools.has(parent)) return this.tools.get(parent).oChildren;
    return $(".o-items", this.outline);
  }

  handle(ev) {
    this.seen++;
    const parent = ev.parent_tool_use_id || null;
    switch (ev.type) {
      case "system":
        if (ev.subtype === "init") {
          this.sessionEl.textContent = (ev.session_id || "").slice(0, 8);
          this.sessionEl.title = `${ev.session_id}\nmodel: ${ev.model}\ncwd: ${ev.cwd}`;
          if (ev.session_id) setSession(ev.session_id);
          this.container(parent).append(h("div", { class: "sys" }, `session ${String(ev.session_id).slice(0, 8)} · ${ev.model || "?"} · ${shortPath(ev.cwd) || ev.cwd}`));
        } else {
          this.container(parent).append(h("div", { class: "sys" }, `system: ${ev.subtype}`));
        }
        break;
      case "assistant":
        for (const block of ev.message?.content || []) this.assistantBlock(block, parent);
        break;
      case "user": {
        const content = ev.message?.content;
        if (typeof content === "string") { this.subPrompt(content, parent); break; }
        for (const block of content || []) {
          if (block.type === "tool_result") this.toolResult(block);
          else if (block.type === "text" && parent) this.subPrompt(block.text, parent);
        }
        break;
      }
      case "result": this.result(ev); break;
      case "lens": this.lens(ev); break;
      default:
        this.container(parent).append(h("div", { class: "sys" }, `${ev.type}${ev.subtype ? ": " + ev.subtype : ""}`));
    }
    bumpFollow();
  }

  assistantBlock(block, parent) {
    const box = this.container(parent);
    if (block.type === "text" && block.text?.trim()) {
      box.append(h("div", { class: "msg md", html: window.Markdown.render(block.text) }));
    } else if (block.type === "thinking" && block.thinking) {
      box.append(h("details", { class: "thinking" }, h("summary", {}, "thinking"), h("div", { class: "md", html: window.Markdown.render(block.thinking) })));
    } else if (block.type === "tool_use") {
      this.toolUse(block, parent);
    }
  }

  subPrompt(text, parent) {
    // Claude Code echoes the subagent's prompt as a user message carrying the parent id.
    const box = this.container(parent);
    if (parent && this.tools.get(parent)?.input?.prompt === text) return;
    box.append(h("div", { class: "sys" }, "→ " + text.slice(0, 200)));
  }

  toolUse(block, parent) {
    const isAgent = block.name === "Task" || block.name === "Agent";
    const statusEl = h("span", { class: "st pending", title: "pending: waiting for the result" });
    const timeEl = h("span", { class: "dur" });
    const body = h("div", { class: "tool-body" });
    const inputView = toolInputView(block.name, block.input);
    if (inputView) body.append(inputView);
    const resultBox = h("div", { class: "result pending-box" }, h("span", { class: "muted" }, "running…"));
    const children = h("div", { class: "children" });
    const card = h("div", { class: `tool ${isAgent ? "agent" : ""}`, id: `tool-${block.id}` },
      h("div", { class: "tool-head", onclick: () => card.classList.toggle("collapsed") },
        statusEl, h("b", { class: "tname" }, block.name), h("span", { class: "tsum" }, toolSummary(block.name, block.input)), timeEl,
        isAgent ? h("span", { class: "tag sub-count" }, "0 events") : null),
      body);
    if (isAgent) {
      body.append(h("div", { class: "children-label" }, "subagent trajectory"), children);
    }
    body.append(resultBox);
    this.container(parent).append(card);
    // Reading an image or a short listing is uninteresting once done; long subagent runs fold too.
    const depth = parent ? (this.tools.get(parent)?.depth ?? 0) + 1 : 0;
    const oItem = h("a", { class: "o-item", href: `#tool-${block.id}`, style: `padding-left:${8 + depth * 14}px`,
      onclick: (e) => { e.preventDefault(); reveal(card); } },
      h("span", { class: "dot pending" }), h("span", { class: "o-name" }, block.name), h("span", { class: "o-sum" }, " " + toolSummary(block.name, block.input).slice(0, 60)));
    const oChildren = h("div", { class: "o-children" });
    const oc = this.outlineContainer(parent);
    oc.append(oItem, oChildren);
    const tool = { id: block.id, name: block.name, input: block.input, card, statusEl, timeEl, resultBox, children, oItem, oChildren,
      depth, parent, started: Date.now(), done: false };
    this.tools.set(block.id, tool);
    for (let p = tool.parent; p; p = this.tools.get(p)?.parent) {
      const anc = this.tools.get(p);
      if (!anc) break;
      anc.subEvents = (anc.subEvents || 0) + 1;
      const c = $(".sub-count", anc.card);
      if (c) c.textContent = `${anc.subEvents} calls`;
    }
    applyFilter();
  }

  toolResult(block) {
    const tool = this.tools.get(block.tool_use_id);
    if (!tool) return;
    const text = resultText(block.content);
    const err = !!block.is_error || /^<tool_use_error>/.test(text);
    tool.done = true;
    tool.statusEl.className = `st ${err ? "error" : "ok"}`;
    tool.statusEl.title = err ? "error" : "done";
    tool.timeEl.textContent = fmtMs(Date.now() - tool.started);
    $(".dot", tool.oItem).className = `dot ${err ? "error" : "ok"}`;
    tool.resultBox.className = `result ${err ? "is-error" : ""}`;
    tool.resultBox.replaceChildren(h("div", { class: "result-label" }, err ? "error" : "result"), foldable(text.replace(/<\/?tool_use_error>/g, "")));
    tool.card.classList.toggle("errored", err);
    if ((tool.name === "Task" || tool.name === "Agent") && (tool.subEvents || 0) > 6) tool.card.classList.add("collapsed");
  }

  result(ev) {
    const cost = ev.total_cost_usd;
    const u = ev.usage || {};
    this.numbers.classList.remove("hidden");
    this.numbers.replaceChildren(
      h("div", { class: "num" }, h("span", {}, "cost"), h("b", {}, cost == null ? "–" : `$${cost.toFixed(4)}`)),
      h("div", { class: "num" }, h("span", {}, "duration"), h("b", {}, fmtMs(ev.duration_ms))),
      h("div", { class: "num" }, h("span", {}, "turns"), h("b", {}, String(ev.num_turns ?? "–"))),
      h("div", { class: "num" }, h("span", {}, "API time"), h("b", {}, fmtMs(ev.duration_api_ms))),
      h("div", { class: "num" }, h("span", {}, "tokens in/out"), h("b", {}, `${u.input_tokens ?? "–"} / ${u.output_tokens ?? "–"}`)),
      h("div", { class: "num" }, h("span", {}, "tool calls"), h("b", {}, String(this.tools.size))));
    if (ev.session_id) setSession(ev.session_id);
  }

  lens(ev) {
    if (ev.subtype === "stderr" || ev.subtype === "stdout") {
      this.stderr.classList.remove("hidden");
      $("pre", this.stderr).textContent += ev.text + "\n";
      return;
    }
    if (ev.subtype !== "run_end") return;
    this.status = ev.status;
    clearInterval(this.tick);
    this.timerEl.textContent = fmtMs(ev.wall_ms);
    this.timerEl.title = "wall clock, measured by the server";
    this.statusEl.className = `pill ${ev.status}`;
    this.statusEl.textContent = ev.status;
    $(".dot", this.outlineHead).className = `dot ${ev.status === "finished" ? "ok" : ev.status === "running" ? "running" : "error"}`;
    for (const t of this.tools.values()) {
      if (!t.done) {
        t.statusEl.className = "st interrupted";
        t.statusEl.title = "no result: the run ended first";
        t.resultBox.replaceChildren(h("span", { class: "muted" }, "no result (run ended)"));
        $(".dot", t.oItem).className = "dot error";
      }
    }
    if (ev.error) {
      this.errorEl.classList.remove("hidden");
      this.errorEl.replaceChildren(h("b", {}, ev.status === "stopped" ? "Stopped: " : "Run failed: "), ev.error);
    }
    if (state.active === this.id) setActive(null);
  }
}

// -- streaming ------------------------------------------------------------------------------------
function attach(view) {
  const src = new EventSource(`/api/runs/${view.id}/events?from=${view.seen}`);
  src.onmessage = (m) => { try { view.handle(JSON.parse(m.data)); } catch (e) { console.error(e, m.data); } };
  src.addEventListener("eof", () => src.close());
  src.onerror = () => {
    src.close();
    if (view.status === "running") setTimeout(() => attach(view), 1000);  // the server keeps every event: resume
  };
}

function addRun(summary) {
  const view = new RunView(summary, state.order.length + 1);
  state.runs.set(view.id, view);
  state.order.push(view.id);
  $("#empty").classList.add("hidden");
  attach(view);
  return view;
}

function setSession(id) {
  state.session = id;
  $("#session").textContent = id ? id.slice(0, 8) : "new";
  $("#session").title = id || "";
}

function setActive(id) {
  state.active = id;
  $("#send").disabled = !!id;
  $("#stop").disabled = !id;
  $("#prompt").disabled = !!id;
  if (!id) $("#prompt").focus();
}

async function send() {
  const prompt = $("#prompt").value.trim();
  if (!prompt || state.active) return;
  const body = { prompt, cwd: $("#cwd").value.trim(), session_id: $("#resume").checked ? state.session : null };
  const r = await fetch("/api/runs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const js = await r.json();
  if (!r.ok) { alert(js.error || r.statusText); return; }
  $("#prompt").value = "";
  localStorage.setItem("lens.cwd", body.cwd);
  state.follow = true;
  const view = addRun({ run_id: js.run_id, prompt, resume: body.session_id, started: Date.now() / 1000 });
  setActive(view.id);
  reveal(view.el, false);
}

async function stop() {
  if (state.active) await fetch(`/api/runs/${state.active}/stop`, { method: "POST" });
}

// -- scrolling, outline, filter ---------------------------------------------------------------------
function reveal(el, flash = true) {
  for (let p = el.parentElement; p; p = p.parentElement) if (p.classList?.contains("collapsed")) p.classList.remove("collapsed");
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  if (flash) { el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 1200); }
}

function nearBottom() {
  const m = $("#main");
  return m.scrollHeight - m.scrollTop - m.clientHeight < 120;
}

function bumpFollow() {
  const m = $("#main");
  if (state.follow) m.scrollTop = m.scrollHeight;
  else $("#jump").classList.remove("hidden");
}

function applyFilter() {
  const q = $("#filter").value.trim().toLowerCase();
  for (const a of document.querySelectorAll(".o-item")) a.classList.toggle("hidden", !!q && !a.textContent.toLowerCase().includes(q));
}

async function showDiff() {
  const last = state.order[state.order.length - 1];
  const panel = $("#diffPanel");
  panel.classList.remove("hidden");
  const body = $("#diffBody");
  if (!last) { body.textContent = "(no run yet)"; return; }
  body.textContent = "loading…";
  const js = await (await fetch(`/api/runs/${last}/diff`)).json();
  body.replaceChildren(...js.diff.split("\n").map((l) =>
    h("span", { class: l.startsWith("+") && !l.startsWith("+++") ? "add" : l.startsWith("-") && !l.startsWith("---") ? "del" : l.startsWith("@@") ? "hunk" : l.startsWith("diff ") ? "file" : "" }, l + "\n")));
}

async function init() {
  state.config = await (await fetch("/api/config")).json();
  $("#backend").textContent = state.config.backend;
  $("#cwd").value = localStorage.getItem("lens.cwd") || state.config.default_cwd;
  const runs = await (await fetch("/api/runs")).json();
  for (const r of runs) {
    const v = addRun(r);
    if (r.status === "running") setActive(v.id);
  }
  const last = runs[runs.length - 1];
  if (last?.session_id) setSession(last.session_id);
  $("#send").onclick = send;
  $("#stop").onclick = stop;
  $("#newSession").onclick = () => setSession(null);
  $("#diffBtn").onclick = showDiff;
  $("#diffClose").onclick = () => $("#diffPanel").classList.add("hidden");
  $("#outlineToggle").onclick = () => $("#outline").classList.toggle("open");
  $("#filter").oninput = applyFilter;
  $("#jump").onclick = () => { state.follow = true; $("#jump").classList.add("hidden"); bumpFollow(); };
  $("#main").addEventListener("scroll", () => {
    state.follow = nearBottom();
    if (state.follow) $("#jump").classList.add("hidden");
  });
  for (const a of document.querySelectorAll(".example")) a.onclick = (e) => { e.preventDefault(); $("#prompt").value = a.textContent; $("#prompt").focus(); };
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); send(); }
    else if (e.key === "Escape" && state.active) stop();
    else if (e.key === "/" && document.activeElement.tagName !== "TEXTAREA" && document.activeElement.tagName !== "INPUT") { e.preventDefault(); $("#filter").focus(); }
  });
}

init();
