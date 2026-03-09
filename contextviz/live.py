from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, List, Optional

from .tracker import ContextReport, report_to_dict


class LiveContextServer:
    """Tiny local dashboard server for live context-window usage."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        max_history: int = 200,
        auto_start: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.max_history = max_history
        self._history: Deque[Dict[str, Any]] = deque(maxlen=max_history)
        self._lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._started = False
        if auto_start:
            self.start()

    @property
    def url(self) -> str:
        if self._httpd:
            host, port = self._httpd.server_address[:2]
            return f"http://{host}:{port}"
        return f"http://{self.host}:{self.port}"

    def start(self) -> "LiveContextServer":
        if self._started:
            return self

        handler = self._make_handler()
        self._httpd = ThreadingHTTPServer((self.host, self.port), handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self._started = True
        return self

    def stop(self) -> None:
        if not self._httpd:
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=1.0)
        self._thread = None
        self._httpd = None
        self._started = False

    def publish(
        self,
        report: ContextReport,
        label: Optional[str] = None,
        stage: str = "prompt_estimate",
        response_usage: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        report_data = report_to_dict(report, include_sections=True)
        usage_block: Optional[Dict[str, Optional[int]]] = None
        if response_usage:
            input_tokens = response_usage.get("input_tokens")
            output_tokens = response_usage.get("output_tokens")
            total_tokens = response_usage.get("total_tokens")
            if total_tokens is None and input_tokens is not None and output_tokens is not None:
                total_tokens = int(input_tokens) + int(output_tokens)
            usage_block = {
                "input_tokens": int(input_tokens) if input_tokens is not None else None,
                "output_tokens": int(output_tokens) if output_tokens is not None else None,
                "total_tokens": int(total_tokens) if total_tokens is not None else None,
            }
            if usage_block["total_tokens"] is None and usage_block["output_tokens"] is not None:
                usage_block["total_tokens"] = int(report_data.get("prompt_tokens") or 0) + int(
                    usage_block["output_tokens"]
                )

            window = int(report_data.get("context_window") or 0)
            if window and usage_block["total_tokens"] is not None:
                usage_block["usage_percent"] = round(
                    (float(usage_block["total_tokens"]) / float(window)) * 100.0, 2
                )
                usage_block["remaining_tokens"] = window - int(usage_block["total_tokens"])

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "label": label or "call",
            "stage": stage,
            "report": report_data,
            "response_usage": usage_block,
        }
        with self._lock:
            self._history.append(entry)
        return entry

    def _snapshot(self) -> Dict[str, Any]:
        with self._lock:
            history = list(self._history)

        latest = history[-1] if history else None
        latest_breakdown: List[Dict[str, Any]] = []
        if latest:
            report = latest["report"]
            sections = dict(report.get("sections") or {})
            reserved_tokens = int(report.get("reserved_tokens") or 0)
            if reserved_tokens:
                sections["reserved"] = reserved_tokens

            scale_total = int(report.get("context_window") or 0)
            if scale_total <= 0:
                scale_total = int(report.get("total_tokens") or 0)

            for name, value in sorted(sections.items(), key=lambda kv: kv[1], reverse=True):
                pct = 0.0
                if scale_total > 0:
                    pct = round((float(value) / float(scale_total)) * 100.0, 2)
                latest_breakdown.append(
                    {"name": name, "tokens": int(value), "percent": pct}
                )

        return {
            "server": {"url": self.url},
            "latest": latest,
            "history": history,
            "latest_breakdown": latest_breakdown,
        }

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
                raw = json.dumps(payload, ensure_ascii=True).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _send_html(self, html: str, code: int = 200) -> None:
                raw = html.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path in ("/", "/index.html"):
                    self._send_html(_DASHBOARD_HTML)
                    return
                if self.path == "/api/state":
                    self._send_json(parent._snapshot())
                    return
                if self.path == "/health":
                    self._send_json({"ok": True, "url": parent.url})
                    return
                self._send_json({"error": "not_found"}, code=404)

        return Handler


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ContextViz Live</title>
  <style>
    :root {
      --bg:#0a101b;
      --panel:#101a2b;
      --panel-2:#0d1625;
      --text:#d6e3ff;
      --muted:#89a0c7;
      --border:#22344f;
      --good:#24b47e;
      --empty:#1a2438;
      --system:#2aa198;
      --tools:#e3b341;
      --user:#57b6ff;
      --assistant:#8a7dff;
      --toolmsg:#ff7b7b;
      --other:#95a4bd;
      --prompt:#4f9bf8;
      --input:#39c2a0;
      --reserved:#8892a8;
      --response:#ff9f43;
    }
    * { box-sizing:border-box; }
    body {
      margin:0;
      font-family:ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      background:radial-gradient(1200px 700px at 20% -20%, #1a2c4b, var(--bg));
      color:var(--text);
    }
    .wrap { max-width:1100px; margin:0 auto; padding:22px; }
    .card {
      background:linear-gradient(180deg, var(--panel), var(--panel-2));
      border:1px solid var(--border);
      border-radius:12px;
      padding:16px;
      margin-bottom:12px;
    }
    h1 { margin:0 0 6px; font-size:21px; }
    .muted { color:var(--muted); font-size:13px; }
    .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-top:8px; }
    .pill {
      border:1px solid var(--border);
      border-radius:999px;
      padding:3px 10px;
      font-size:12px;
      color:var(--muted);
      background:#0b1322;
    }
    .ok { color:var(--good); }
    .bar {
      height:18px;
      background:#091021;
      border:1px solid var(--border);
      border-radius:999px;
      overflow:hidden;
      margin:12px 0 6px;
    }
    .fill {
      height:100%;
      background:linear-gradient(90deg, #2d7ff9, #35c2f1);
      width:0%;
      transition:width .25s linear;
    }
    .map-wrap { margin-top:12px; }
    .map {
      display:grid;
      grid-template-columns:repeat(50, minmax(0, 1fr));
      gap:2px;
      padding:8px;
      border:1px solid var(--border);
      border-radius:10px;
      background:#090f1c;
    }
    .cell {
      width:100%;
      aspect-ratio:1 / 1;
      border-radius:2px;
      background:var(--empty);
    }
    .legend {
      display:flex;
      flex-wrap:wrap;
      gap:6px 10px;
      margin-top:10px;
    }
    .legend-item {
      display:inline-flex;
      align-items:center;
      gap:6px;
      border:1px solid var(--border);
      border-radius:999px;
      padding:2px 8px;
      color:var(--muted);
      font-size:12px;
      background:#0b1322;
    }
    .dot {
      width:10px;
      height:10px;
      border-radius:2px;
      display:inline-block;
      background:var(--empty);
    }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th, td { text-align:left; border-bottom:1px solid var(--border); padding:8px 6px; }
    th { color:var(--muted); font-weight:600; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>ContextViz Live</h1>
      <div class="muted">Live context memory map with section-colored cells. Refresh: 1s.</div>
      <div class="row">
        <span class="pill" id="model">model: n/a</span>
        <span class="pill" id="window">window: n/a</span>
        <span class="pill" id="totals">prompt+reserved: 0</span>
        <span class="pill" id="output">output: n/a</span>
        <span class="pill ok" id="server">state: waiting</span>
      </div>
      <div class="bar"><div class="fill" id="usageFill"></div></div>
      <div class="muted" id="usageText">usage: n/a</div>
      <div class="map-wrap">
        <div class="map" id="contextMap"></div>
      </div>
      <div class="legend" id="legend"></div>
    </div>

    <div class="card">
      <div><strong>Latest Breakdown</strong></div>
      <table>
        <thead><tr><th>Section</th><th>Tokens</th><th>% of window/total</th></tr></thead>
        <tbody id="breakdownBody"><tr><td colspan="3" class="muted">No calls yet</td></tr></tbody>
      </table>
    </div>

    <div class="card">
      <div><strong>Recent Calls</strong></div>
      <table>
        <thead><tr><th>Timestamp</th><th>Label</th><th>Stage</th><th>Prompt</th><th>Output</th><th>Total</th></tr></thead>
        <tbody id="historyBody"><tr><td colspan="6" class="muted">No calls yet</td></tr></tbody>
      </table>
    </div>
  </div>

  <script>
    const SECTION_COLORS = {
      'system': 'var(--system)',
      'tools': 'var(--tools)',
      'messages.user': 'var(--user)',
      'messages.assistant': 'var(--assistant)',
      'messages.tool': 'var(--toolmsg)',
      'messages.other': 'var(--other)',
      'prompt': 'var(--prompt)',
      'input': 'var(--input)',
      'reserved': 'var(--reserved)',
      'response.output': 'var(--response)',
      'empty': 'var(--empty)',
    };

    function buildMapCells(sections, contextWindow, totalTokens) {
      const CELLS = 500;
      const scale = contextWindow > 0 ? contextWindow : Math.max(totalTokens, 1);
      const orderedKeys = [
        'system', 'tools', 'messages.user', 'messages.assistant',
        'messages.tool', 'messages.other', 'prompt', 'input', 'reserved', 'response.output'
      ];

      const raw = [];
      for (const key of orderedKeys) {
        const value = Number(sections[key] || 0);
        if (value > 0) {
          raw.push({ key, exact: (value / scale) * CELLS });
        }
      }

      const counts = {};
      let used = 0;
      for (const r of raw) {
        counts[r.key] = Math.floor(r.exact);
        used += counts[r.key];
      }

      let remainder = Math.max(0, Math.min(CELLS, Math.round((totalTokens / scale) * CELLS) - used));
      raw.sort((a, b) => (b.exact - Math.floor(b.exact)) - (a.exact - Math.floor(a.exact)));
      let idx = 0;
      while (remainder > 0 && raw.length > 0) {
        counts[raw[idx % raw.length].key] += 1;
        remainder -= 1;
        idx += 1;
      }

      const cells = [];
      for (const key of orderedKeys) {
        const n = counts[key] || 0;
        for (let i = 0; i < n; i++) cells.push(key);
      }
      while (cells.length < CELLS) cells.push('empty');
      return cells.slice(0, CELLS);
    }

    function renderMap(cells) {
      const map = document.getElementById('contextMap');
      map.innerHTML = cells.map(name =>
        `<span class="cell" style="background:${SECTION_COLORS[name] || SECTION_COLORS.empty}" title="${name}"></span>`
      ).join('');
    }

    function renderLegend(sections) {
      const legend = document.getElementById('legend');
      const keys = [
        'system', 'tools', 'messages.user', 'messages.assistant',
        'messages.tool', 'messages.other', 'prompt', 'input', 'reserved', 'response.output', 'empty'
      ];
      const active = keys.filter(k => k === 'empty' || Number(sections[k] || 0) > 0);
      legend.innerHTML = active.map(k =>
        `<span class="legend-item"><i class="dot" style="background:${SECTION_COLORS[k]}"></i>${k}</span>`
      ).join('');
    }

    async function refresh() {
      try {
        const response = await fetch('/api/state', { cache: 'no-store' });
        const state = await response.json();
        const latest = state.latest;
        document.getElementById('server').textContent = 'state: live';
        if (!latest) { return; }

        const report = latest.report || {};
        const responseUsage = latest.response_usage || {};
        const contextWindow = Number(report.context_window || 0);
        const estimatedTotal = Number(report.total_tokens || 0);
        const actualTotal = Number(responseUsage.total_tokens || 0);
        const outputTokens = responseUsage.output_tokens;
        const total = actualTotal > 0 ? actualTotal : estimatedTotal;
        const usage = responseUsage.usage_percent ?? report.usage_percent;
        document.getElementById('model').textContent = `model: ${report.model || 'unknown'}`;
        document.getElementById('window').textContent = `window: ${contextWindow || 'n/a'}`;
        document.getElementById('totals').textContent = `prompt+reserved: ${estimatedTotal}`;
        document.getElementById('output').textContent = `output: ${outputTokens ?? 'n/a'}`;
        const remaining = responseUsage.remaining_tokens ?? report.remaining_tokens;
        document.getElementById('usageText').textContent = `actual total: ${total} | usage: ${usage ?? 'n/a'}% | remaining: ${remaining ?? 'n/a'}`;
        document.getElementById('usageFill').style.width = `${Math.max(0, Math.min(100, Number(usage || 0)))}%`;

        const sections = Object.assign({}, report.sections || {});
        sections.reserved = Number(report.reserved_tokens || 0);
        sections['response.output'] = Number(outputTokens || 0);
        const cells = buildMapCells(sections, contextWindow, total);
        renderMap(cells);
        renderLegend(sections);

        const breakdown = state.latest_breakdown || [];
        const breakdownBody = document.getElementById('breakdownBody');
        breakdownBody.innerHTML = breakdown.length
          ? breakdown.map(row => `<tr><td>${row.name}</td><td>${row.tokens}</td><td>${row.percent}%</td></tr>`).join('')
          : `<tr><td colspan="3" class="muted">No sections</td></tr>`;

        const history = state.history || [];
        const historyBody = document.getElementById('historyBody');
        const tail = history.slice(-15).reverse();
        historyBody.innerHTML = tail.length
          ? tail.map(item => {
              const rep = item.report || {};
              const use = item.response_usage || {};
              const out = use.output_tokens ?? 'n/a';
              const totalVal = use.total_tokens ?? rep.total_tokens ?? 0;
              return `<tr><td>${item.timestamp}</td><td>${item.label}</td><td>${item.stage || 'n/a'}</td><td>${rep.prompt_tokens || 0}</td><td>${out}</td><td>${totalVal}</td></tr>`;
            }).join('')
          : `<tr><td colspan="6" class="muted">No calls yet</td></tr>`;
      } catch (_) {
        document.getElementById('server').textContent = 'state: disconnected';
      }
    }

    setInterval(refresh, 1000);
    refresh();
  </script>
</body>
</html>
"""
