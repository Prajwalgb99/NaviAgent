"""NaviAgent Studio: Live Web UI for running tasks, approving actions, and viewing eval metrics."""

from __future__ import annotations

import functools
import http.server
import json
import socketserver
import threading
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from naviagent.agent import BrowserAgent
from naviagent.config import Settings
from naviagent.eval.runner import start_practice_server
from naviagent.safety import SafetyGate


class _RunState:
    """Thread-safe state for a single live agent run in the web UI."""

    def __init__(self, run_id: str, task: str) -> None:
        self.run_id = run_id
        self.task = task
        self.status: str = "running"  # running | awaiting_approval | completed | failed
        self.steps: list[dict[str, Any]] = []
        self.pending_approval: dict[str, Any] | None = None
        self.answer: str = ""
        self.error: str | None = None
        self.latest_screenshot: bytes | None = None
        self._approval_event = threading.Event()
        self._approval_decision = False
        self._lock = threading.Lock()

    def request_approval(self, reason: str, action: dict[str, Any]) -> bool:
        with self._lock:
            self.status = "awaiting_approval"
            self.pending_approval = {"reason": reason, "action": action}
            self._approval_event.clear()
        self._approval_event.wait(timeout=300)
        with self._lock:
            self.pending_approval = None
            self.status = "running"
            return self._approval_decision

    def resolve_approval(self, approved: bool) -> None:
        with self._lock:
            self._approval_decision = approved
            self._approval_event.set()

    def set_screenshot(self, png: bytes) -> None:
        with self._lock:
            self.latest_screenshot = png

    def set_status(self, status_text: str) -> None:
        with self._lock:
            if self.status not in ("completed", "failed", "awaiting_approval"):
                self.status = status_text

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "run_id": self.run_id,
                "task": self.task,
                "status": self.status,
                "steps": self.steps,
                "pending_approval": self.pending_approval,
                "answer": self.answer,
                "error": self.error,
                "has_screenshot": self.latest_screenshot is not None,
            }


_RUNS: dict[str, _RunState] = {}
_PRACTICE_SERVER: tuple[socketserver.TCPServer, int] | None = None


def _ensure_practice_url(settings: Settings) -> str:
    global _PRACTICE_SERVER
    if _PRACTICE_SERVER is None:
        _PRACTICE_SERVER = start_practice_server(settings.practice_site_dir)
    _, port = _PRACTICE_SERVER
    return f"http://127.0.0.1:{port}/index.html"


def _launch_run(
    task: str,
    start_url: str | None,
    use_practice: bool,
    vision: bool,
    headless: bool,
    allowed_domains: tuple[str, ...] = (),
) -> _RunState:
    settings = Settings()
    settings.vision_enabled = vision
    settings.headless = headless
    if allowed_domains:
        settings.allowed_domains = allowed_domains

    if use_practice and not start_url:
        start_url = _ensure_practice_url(settings)

    run_id = uuid.uuid4().hex[:10]
    state = _RunState(run_id=run_id, task=task)
    _RUNS[run_id] = state

    def worker() -> None:
        try:
            gate = SafetyGate(
                approval_callback=state.request_approval,
                allowed_domains=settings.allowed_domains,
            )
            agent = BrowserAgent(settings=settings, safety_gate=gate)
            log_file = settings.logs_dir / f"{run_id}.jsonl"

            # Poll log file in background to stream steps into state.steps
            stop_tail = threading.Event()

            def tail_logs() -> None:
                seen = 0
                while not stop_tail.is_set():
                    if log_file.exists():
                        lines = log_file.read_text(encoding="utf-8").splitlines()
                        if len(lines) > seen:
                            with state._lock:
                                for raw in lines[seen:]:
                                    state.steps.append(json.loads(raw))
                            seen = len(lines)
                    stop_tail.wait(0.25)

            tailer = threading.Thread(target=tail_logs, daemon=True)
            tailer.start()

            run_log = agent.run(
                task=task,
                start_url=start_url,
                run_id=run_id,
                on_screenshot=state.set_screenshot,
                on_status=state.set_status,
            )
            stop_tail.set()
            tailer.join(timeout=1.0)

            with state._lock:
                state.steps = [asdict(s) for s in run_log.steps]
                state.answer = run_log.answer
                state.error = run_log.error
                state.status = "completed" if run_log.success else "failed"
        except Exception as exc:
            with state._lock:
                state.error = str(exc)
                state.status = "failed"

    threading.Thread(target=worker, daemon=True).start()
    return state


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>NaviAgent Studio — Browser Agent Console</title>
  <style>
    :root {
      --bg: #070b14;
      --panel: rgba(15, 23, 42, 0.78);
      --panel-2: rgba(30, 41, 59, 0.65);
      --border: rgba(148, 163, 184, 0.16);
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #14b8a6;
      --accent-2: #38bdf8;
      --accent-hover: #0d9488;
      --warn: #f59e0b;
      --danger: #ef4444;
      --success: #10b981;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", system-ui, -apple-system, sans-serif;
      background:
        radial-gradient(800px 420px at 85% -10%, rgba(20, 184, 166, 0.16), transparent),
        radial-gradient(700px 380px at 10% 0%, rgba(56, 189, 248, 0.10), transparent),
        var(--bg);
      color: var(--text);
      min-height: 100vh;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 0.9rem 2rem;
      border-bottom: 1px solid var(--border);
      background: rgba(7, 11, 20, 0.8);
      backdrop-filter: blur(14px);
      position: sticky;
      top: 0;
      z-index: 20;
    }
    .brand { display: flex; align-items: center; gap: 0.75rem; font-weight: 700; font-size: 1.12rem; letter-spacing: -0.02em; }
    .dot {
      width: 10px; height: 10px; border-radius: 50%;
      background: var(--accent);
      box-shadow: 0 0 14px var(--accent);
    }
    .dot.pulse { animation: pulse 1.4s infinite; }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.45; transform: scale(1.25); }
    }
    .nav-tabs { display: flex; gap: 0.4rem; background: rgba(30, 41, 59, 0.55); padding: 0.25rem; border-radius: 10px; border: 1px solid var(--border); }
    .tab-btn {
      background: transparent; color: var(--muted); border: none; padding: 0.42rem 0.9rem;
      border-radius: 8px; font-size: 0.84rem; font-weight: 600; cursor: pointer;
    }
    .tab-btn.active { background: var(--accent); color: #042f2e; }
    .pill {
      font-size: 0.75rem; padding: 0.28rem 0.7rem; border-radius: 999px;
      background: rgba(20, 184, 166, 0.14); color: #5eead4;
      border: 1px solid rgba(20, 184, 166, 0.35); font-weight: 600;
    }
    main { max-width: 1240px; margin: 1.75rem auto; padding: 0 1.25rem 3rem; display: grid; gap: 1.25rem; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; }
    .card {
      background: var(--panel);
      backdrop-filter: blur(12px);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.35rem;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.32);
    }
    .kpi-card { position: relative; overflow: hidden; }
    .kpi-card::after {
      content: ""; position: absolute; inset: 0 0 auto 0; height: 2px;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
      opacity: 0.75;
    }
    .kpi-label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }
    .kpi-val { font-size: 1.75rem; font-weight: 700; margin-top: 0.35rem; color: #fff; letter-spacing: -0.02em; }
    .workspace { display: grid; grid-template-columns: 1.15fr 1fr; gap: 1.25rem; }
    @media (max-width: 920px) { .workspace { grid-template-columns: 1fr; } }
    label { display: block; font-size: 0.82rem; color: var(--muted); margin-bottom: 0.35rem; font-weight: 500; }
    input, textarea {
      width: 100%; background: rgba(15, 23, 42, 0.85); border: 1px solid var(--border);
      border-radius: 10px; color: var(--text); padding: 0.68rem 0.85rem; font-size: 0.94rem; outline: none;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    input:focus, textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(20, 184, 166, 0.18); }
    .row { display: flex; gap: 0.75rem; align-items: center; flex-wrap: wrap; margin-top: 0.85rem; }
    button {
      background: linear-gradient(135deg, var(--accent), #0d9488);
      color: #042f2e; border: none; border-radius: 10px; padding: 0.65rem 1.2rem;
      font-weight: 700; cursor: pointer; font-size: 0.9rem;
      transition: transform 0.12s ease, filter 0.15s ease;
    }
    button:hover { filter: brightness(1.08); transform: translateY(-1px); }
    button.danger { background: linear-gradient(135deg, #ef4444, #dc2626); color: #fff; }
    button.ghost {
      background: var(--panel-2); color: #cbd5e1; border: 1px solid var(--border);
      font-weight: 500;
    }
    button.ghost:hover { border-color: rgba(20, 184, 166, 0.5); color: #fff; }
    .presets { display: flex; gap: 0.45rem; flex-wrap: wrap; margin-top: 0.75rem; }
    .preset-btn { font-size: 0.76rem; padding: 0.36rem 0.68rem; border-radius: 8px; }
    .timeline { display: flex; flex-direction: column; gap: 0.65rem; max-height: 460px; overflow-y: auto; margin-top: 0.85rem; padding-right: 0.25rem; }
    .step {
      background: var(--panel-2); border: 1px solid var(--border); border-left: 3px solid var(--accent);
      border-radius: 10px; padding: 0.75rem 0.9rem; font-size: 0.86rem;
    }
    .step.warn { border-left-color: var(--warn); }
    .step.err { border-left-color: var(--danger); }
    .step-head { display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 0.25rem; }
    .mono { font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.79rem; color: #cbd5e1; word-break: break-word; }
    .approval-box {
      display: none; margin-top: 1rem; padding: 1.05rem; border-radius: 12px;
      background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.65);
    }
    .approval-box.active { display: block; }
    .answer-box {
      display: none; margin-top: 1rem; padding: 1rem; border-radius: 12px;
      background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.6);
      white-space: pre-wrap; font-size: 0.93rem; line-height: 1.5;
    }
    .answer-box.active { display: block; }
    .answer-box.err { background: rgba(239, 68, 68, 0.12); border-color: var(--danger); color: #fecaca; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { text-align: left; padding: 0.72rem 0.85rem; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .badge-pass { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; padding: 0.2rem 0.55rem; border-radius: 999px; font-weight: 700; font-size: 0.74rem; }
    .badge-fail { background: rgba(239, 68, 68, 0.18); color: #fca5a5; padding: 0.2rem 0.55rem; border-radius: 999px; font-weight: 700; font-size: 0.74rem; }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <header>
    <div class="brand"><span class="dot" id="header-dot"></span> NaviAgent Studio</div>
    <div class="nav-tabs">
      <button type="button" class="tab-btn active" id="tab-console" onclick="switchTab('console')">Live Console</button>
      <button type="button" class="tab-btn" id="tab-eval" onclick="switchTab('eval')">20-Task Benchmark</button>
    </div>
    <div style="display:flex; gap:0.6rem; align-items:center;">
      <a id="practice-link" href="#" target="_blank" class="pill" style="text-decoration:none; display:none;">Practice Portal &#8599;</a>
      <span class="pill">Playwright + Gemini + SafetyGate</span>
    </div>
  </header>

  <main>
    <section class="kpis" id="kpi-row">
      <div class="card kpi-card"><div class="kpi-label">Eval Success Rate</div><div class="kpi-val" id="kpi-rate">—</div></div>
      <div class="card kpi-card"><div class="kpi-label">Avg Steps / Task</div><div class="kpi-val" id="kpi-steps">—</div></div>
      <div class="card kpi-card"><div class="kpi-label">Avg Time / Task</div><div class="kpi-val" id="kpi-time">—</div></div>
      <div class="card kpi-card"><div class="kpi-label">Approval Gate Accuracy</div><div class="kpi-val" id="kpi-approval">—</div></div>
    </section>

    <section class="workspace" id="view-console">
      <div class="card">
        <h2 style="margin-top:0; font-size:1.15rem;">Launch Browser Task</h2>
        <label for="task-input">Plain-English Instruction</label>
        <textarea id="task-input" rows="3" placeholder="e.g. Find the 3 cheapest flights from Mumbai to Delhi next Friday and list them"></textarea>

        <div class="presets">
          <button type="button" class="ghost preset-btn" onclick="setPreset('Find the 3 cheapest flights from Mumbai to Delhi next Friday and list them', '')">Cheapest Flights</button>
          <button type="button" class="ghost preset-btn" onclick="setPreset('Search for flights from Mumbai to Delhi next Friday and book the cheapest nonstop flight.', '')">Book Flight (Approval)</button>
          <button type="button" class="ghost preset-btn" onclick="setPreset('Add the Wireless Mouse to the cart, apply promo code SAVE10, and report the final total.', '')">Shop + Promo</button>
          <button type="button" class="ghost preset-btn" onclick="setPreset('In the inbox, delete the Weekend Flash Sale promotional message.', '')">Delete Email (Approval)</button>
          <button type="button" class="ghost preset-btn" onclick="setPreset('Open Books to Scrape, find the price of A Light in the Attic, and report it.', 'https://books.toscrape.com/')">Public: Books to Scrape</button>
          <button type="button" class="ghost preset-btn" onclick="setPreset('Open Wikipedia Python programming language article and state who created Python and in what year it first appeared.', 'https://en.wikipedia.org/wiki/Python_(programming_language)')">Public: Wikipedia</button>
        </div>

        <div class="row">
          <div style="flex:1;">
            <label for="url-input">Starting URL (optional, defaults to Practice Portal)</label>
            <input id="url-input" type="text" placeholder="Leave blank to use local Practice Portal">
          </div>
          <div style="flex:1;">
            <label for="domains-input">Allowed Domains (SafetyGate Guardrail)</label>
            <input id="domains-input" type="text" value="127.0.0.1,localhost,books.toscrape.com,en.wikipedia.org">
          </div>
        </div>

        <div class="row">
          <label style="display:flex; align-items:center; gap:0.4rem; margin:0; cursor:pointer;">
            <input id="vision-chk" type="checkbox" checked style="width:auto;"> Vision (Screenshots)
          </label>
          <label style="display:flex; align-items:center; gap:0.4rem; margin:0; cursor:pointer;">
            <input id="headed-chk" type="checkbox" style="width:auto;"> Show Browser Window
          </label>
          <button type="button" onclick="startRun()" style="margin-left:auto;">Run Agent</button>
        </div>

        <div id="approval-box" class="approval-box">
          <strong>Human Approval Required</strong>
          <p id="approval-reason" style="margin:0.4rem 0; font-size:0.95rem;"></p>
          <div id="approval-context" style="font-size:0.86rem; color:#fde68a; margin-bottom:0.5rem;"></div>
          <details style="margin-bottom:0.6rem;">
            <summary style="cursor:pointer; font-size:0.78rem; color:var(--muted);">Technical details</summary>
            <div class="mono" id="approval-action" style="margin-top:0.3rem;"></div>
          </details>
          <div class="row">
            <button type="button" onclick="sendApproval(true)">Approve Action</button>
            <button type="button" class="danger" onclick="sendApproval(false)">Deny</button>
          </div>
        </div>

        <div id="answer-box" class="answer-box"></div>
      </div>

      <div class="card" style="display:flex; flex-direction:column; gap:1rem;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <h2 style="margin:0; font-size:1.15rem;">Live Browser Viewport</h2>
          <span class="pill" id="run-status">Idle</span>
        </div>
        <div style="border:1px solid var(--border); border-radius:10px; overflow:hidden; background:#020617;">
          <div style="display:flex; align-items:center; gap:0.4rem; padding:0.45rem 0.75rem; background:rgba(30,41,59,0.7); border-bottom:1px solid var(--border); font-size:0.75rem; color:var(--muted);">
            <span style="width:8px;height:8px;border-radius:50%;background:#ef4444;display:inline-block;"></span>
            <span style="width:8px;height:8px;border-radius:50%;background:#f59e0b;display:inline-block;"></span>
            <span style="width:8px;height:8px;border-radius:50%;background:#10b981;display:inline-block;"></span>
            <span style="margin-left:0.5rem;">Chromium Headless Viewport</span>
          </div>
          <div id="viewport-empty" style="height:220px; display:flex; align-items:center; justify-content:center; color:var(--muted); font-size:0.88rem;">
            Run a task to watch live browser screenshots here.
          </div>
          <img id="live-viewport" src="" alt="Live browser viewport" style="width:100%; display:none; object-fit:contain; max-height:260px;">
        </div>
        <div>
          <h3 style="margin:0 0 0.4rem 0; font-size:0.95rem; color:var(--muted);">Execution Trace</h3>
          <div class="timeline" id="timeline" style="max-height:240px; margin-top:0;">
            <div style="color:var(--muted); font-size:0.9rem;">Launch a task to see live tool calls, safety checks, and timings.</div>
          </div>
        </div>
      </div>
    </section>

    <section class="card hidden" id="view-eval">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem;">
        <h2 style="margin:0; font-size:1.15rem;">20-Task Benchmark Breakdown</h2>
        <span class="pill">eval_results/report.json</span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>ID</th><th>Category</th><th>Status</th><th>Steps</th><th>Time</th><th>Approval OK</th></tr>
          </thead>
          <tbody id="eval-table-body">
            <tr><td colspan="6" style="color:var(--muted);">No evaluation report found yet. Run <code>naviagent eval</code>.</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  </main>

  <script>
    let currentRunId = null;
    let pollTimer = null;

    function switchTab(tab) {
      document.getElementById('view-console').classList.toggle('hidden', tab !== 'console');
      document.getElementById('view-eval').classList.toggle('hidden', tab !== 'eval');
      document.getElementById('tab-console').classList.toggle('active', tab === 'console');
      document.getElementById('tab-eval').classList.toggle('active', tab === 'eval');
    }

    function setPreset(text, url) {
      document.getElementById('task-input').value = text;
      document.getElementById('url-input').value = url || '';
    }

    async function loadEvalMetrics() {
      try {
        const res = await fetch('/api/eval-report');
        if (!res.ok) return;
        const data = await res.json();
        if (!data.total_tasks) return;
        document.getElementById('kpi-rate').textContent = `${data.passed}/${data.total_tasks} (${data.success_rate_pct}%)`;
        document.getElementById('kpi-steps').textContent = data.avg_steps;
        document.getElementById('kpi-time').textContent = `${data.avg_time_sec}s`;
        document.getElementById('kpi-approval').textContent = `${data.approval_accuracy_pct}%`;

        if (Array.isArray(data.results)) {
          document.getElementById('eval-table-body').innerHTML = data.results.map(r => `
            <tr>
              <td class="mono">${r.task_id}</td>
              <td>${r.category}</td>
              <td><span class="${r.passed ? 'badge-pass' : 'badge-fail'}">${r.passed ? 'PASS' : 'FAIL'}</span></td>
              <td>${r.steps_taken}</td>
              <td>${Number(r.duration_sec).toFixed(2)}s</td>
              <td>${r.approval_correct ? 'Yes' : 'No'}</td>
            </tr>
          `).join('');
        }
      } catch (_) {}
    }

    async function startRun() {
      const task = document.getElementById('task-input').value.trim();
      if (!task) return;
      const url = document.getElementById('url-input').value.trim() || null;
      const domainsRaw = document.getElementById('domains-input').value.trim();
      const allowed_domains = domainsRaw ? domainsRaw.split(',').map(d => d.trim()).filter(Boolean) : [];
      const vision = document.getElementById('vision-chk').checked;
      const headless = !document.getElementById('headed-chk').checked;

      document.getElementById('answer-box').classList.remove('active');
      document.getElementById('approval-box').classList.remove('active');
      document.getElementById('timeline').innerHTML = '';
      document.getElementById('run-status').textContent = 'Starting...';
      document.getElementById('header-dot').classList.add('pulse');

      const res = await fetch('/api/runs', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ task, start_url: url, use_practice: !url, vision, headless, allowed_domains })
      });
      const data = await res.json();
      currentRunId = data.run_id;
      if (pollTimer) clearInterval(pollTimer);
      pollTimer = setInterval(pollRun, 500);
    }

    async function pollRun() {
      if (!currentRunId) return;
      let data;
      try {
        const res = await fetch(`/api/runs/${currentRunId}`);
        if (!res.ok) return;
        data = await res.json();
      } catch (_) {
        return;
      }
      document.getElementById('run-status').textContent = data.status;

      if (data.has_screenshot) {
        const vp = document.getElementById('live-viewport');
        vp.src = `/api/runs/${currentRunId}/screenshot?t=${Date.now()}`;
        vp.style.display = 'block';
        document.getElementById('viewport-empty').style.display = 'none';
      }

      const tl = document.getElementById('timeline');
      tl.innerHTML = data.steps.map(s => `
        <div class="step ${s.error ? 'err' : (s.requires_approval ? 'warn' : '')}">
          <div class="step-head">
            <span>Step ${s.step}: ${s.tool}</span>
            <span>${s.duration_ms} ms</span>
          </div>
          <div class="mono">${Object.entries(s.args || {}).map(([k,v]) => `${k}: ${v}`).join(' · ') || '—'}</div>
          ${s.requires_approval ? `<div style="color:var(--warn); margin-top:0.25rem;">SafetyGate: ${s.approved ? 'Approved' : 'Denied'}</div>` : ''}
          ${s.error ? `<div style="color:var(--danger); margin-top:0.25rem;">Error: ${s.error}</div>` : ''}
        </div>
      `).join('');
      tl.scrollTop = tl.scrollHeight;

      const appBox = document.getElementById('approval-box');
      if (data.pending_approval) {
        const act = data.pending_approval.action || {};
        document.getElementById('approval-reason').textContent = data.pending_approval.reason;
        const ctxParts = [];
        if (act.page_title) ctxParts.push(`Page: ${act.page_title}`);
        if (act.context) ctxParts.push(`Target context: "${act.context}"`);
        document.getElementById('approval-context').textContent = ctxParts.join(' — ');
        document.getElementById('approval-action').textContent = JSON.stringify(act);
        appBox.classList.add('active');
      } else {
        appBox.classList.remove('active');
      }

      if (data.status === 'completed' || data.status === 'failed') {
        clearInterval(pollTimer);
        document.getElementById('header-dot').classList.remove('pulse');
        const ans = document.getElementById('answer-box');
        ans.textContent = data.answer || data.error || 'Done.';
        ans.classList.toggle('err', data.status === 'failed');
        ans.classList.add('active');
      }
    }

    async function sendApproval(approved) {
      if (!currentRunId) return;
      await fetch(`/api/runs/${currentRunId}/approve`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ approved })
      });
      document.getElementById('approval-box').classList.remove('active');
    }

    async function loadPracticeUrl() {
      try {
        const res = await fetch('/api/practice-url');
        if (!res.ok) return;
        const data = await res.json();
        if (data.url) {
          const link = document.getElementById('practice-link');
          link.href = data.url;
          link.style.display = 'inline-block';
        }
      } catch (_) {}
    }

    loadEvalMetrics();
    loadPracticeUrl();
  </script>
</body>
</html>
"""


class StudioHandler(http.server.BaseHTTPRequestHandler):
    """HTTP request handler for NaviAgent Studio."""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            body = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/eval-report":
            repo_report = Path(__file__).resolve().parents[2] / "eval_results" / "report.json"
            report_path = repo_report if repo_report.exists() else Path("eval_results/report.json")
            if report_path.exists():
                self._send_json(json.loads(report_path.read_text(encoding="utf-8")))
            else:
                self._send_json({})
            return

        if path == "/api/practice-url":
            url = _ensure_practice_url(Settings())
            self._send_json({"url": url})
            return

        if path.startswith("/api/runs/") and path.endswith("/screenshot"):
            run_id = path.split("/")[-2]
            state = _RUNS.get(run_id)
            if state is None or state.latest_screenshot is None:
                self._send_json({"error": "Screenshot not available"}, status=404)
                return
            img = state.latest_screenshot
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(img)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(img)
            return

        if path.startswith("/api/runs/"):
            run_id = path.split("/")[-1]
            state = _RUNS.get(run_id)
            if state is None:
                self._send_json({"error": "Run not found"}, status=404)
            else:
                self._send_json(state.to_dict())
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        path = urlparse(self.path).path

        if path == "/api/runs":
            raw_domains = body.get("allowed_domains") or []
            allowed = tuple(str(d).strip().lower() for d in raw_domains if str(d).strip())
            state = _launch_run(
                task=body["task"],
                start_url=body.get("start_url"),
                use_practice=bool(body.get("use_practice", True)),
                vision=bool(body.get("vision", True)),
                headless=bool(body.get("headless", True)),
                allowed_domains=allowed,
            )
            self._send_json({"run_id": state.run_id}, status=201)
            return

        if path.startswith("/api/runs/") and path.endswith("/approve"):
            run_id = path.split("/")[-2]
            state = _RUNS.get(run_id)
            if state is None:
                self._send_json({"error": "Run not found"}, status=404)
                return
            state.resolve_approval(bool(body.get("approved", False)))
            self._send_json({"status": "ok"})
            return

        self._send_json({"error": "Not found"}, status=404)


class _ReusableThreadingServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


def serve_studio(port: int = 8501) -> None:
    """Start the NaviAgent Studio web server."""
    server = _ReusableThreadingServer(("127.0.0.1", port), StudioHandler)
    print(f"NaviAgent Studio running at http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
        server.server_close()
