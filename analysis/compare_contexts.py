from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from contextviz import analyze_payload, render_report, report_to_dict

DEFAULT_TASK = (
    "You are helping a teammate. Summarize the key risks and next steps from this note: "
    "We are migrating a small service to a new queue; docs are thin; we need a rollback plan; "
    "SLA is 99.9%; the backlog has 3 high-priority bugs. Keep it under 6 bullets."
)

DEFAULT_SKILLS = """# Skills.md (example)

- Always start by clarifying scope and success criteria.
- Prefer precise, testable outputs over long explanations.
- When asked to code, produce working code first, then explain.
- Use repository-local patterns and tools when available.
- Keep answers concise unless the user asks for depth.
"""

DEFAULT_AGENTS = """# AGENTS.md (example)

You are Codex, a coding agent running in a CLI environment.
- Default to small, safe changes that are easy to review.
- Use fast search tools first, then open files as needed.
- Avoid destructive commands unless explicitly requested.
- When you change code, summarize what changed and why.
- Provide next-step suggestions (tests, commands) when relevant.
"""

DEFAULT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_repo",
            "description": "Search the repository for a keyword.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_file",
            "description": "Open a file by path and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run project tests.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _read_text(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def _load_tools(path: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and "tools" in data:
        data = data["tools"]
    if not isinstance(data, list):
        raise ValueError("tools file must be a JSON list or {tools:[...]}")
    return data


def _make_payload(
    system_text: str,
    user_text: str,
    model: str,
    context_window: int,
    tools: Optional[List[Dict[str, Any]]] = None,
    reserved_tokens: int = 512,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "context_window": context_window,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": reserved_tokens,
    }
    if tools:
        payload["tools"] = tools
    return payload


def _estimate_latency_ms(total_tokens: int, tps: float) -> float:
    if tps <= 0:
        return 0.0
    return (total_tokens / tps) * 1000.0


def _color_for_section(section: str) -> str:
    palette = {
        "system": "#2aa198",
        "tools": "#b58900",
        "messages.user": "#859900",
        "messages.assistant": "#268bd2",
        "messages.tool": "#dc322f",
        "messages.other": "#93a1a1",
        "prompt": "#268bd2",
        "input": "#859900",
        "reserved": "#586e75",
    }
    return palette.get(section, "#93a1a1")


def _render_html_report(
    reports: Dict[str, Dict[str, Any]],
    out_path: str,
    context_window: int,
    tps: float,
) -> None:
    rows = []
    bars = []
    for name, data in reports.items():
        prompt = data["prompt_tokens"]
        reserved = data["reserved_tokens"]
        total = data["total_tokens"]
        percent = data.get("usage_percent")
        remaining = data.get("remaining_tokens")
        latency = _estimate_latency_ms(total, tps)
        rows.append(
            {
                "name": name,
                "prompt": prompt,
                "reserved": reserved,
                "total": total,
                "percent": percent,
                "remaining": remaining,
                "latency": latency,
            }
        )
        sections = dict(data.get("sections", {}))
        if data.get("reserved_tokens"):
            sections["reserved"] = data["reserved_tokens"]
        bars.append({"name": name, "sections": sections})

    css = """
:root {
  --bg: #0f172a;
  --panel: #111827;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --border: #1f2937;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "IBM Plex Mono", "Fira Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  background: radial-gradient(circle at top, #1e293b, #0f172a 60%);
  color: var(--text);
}
.wrapper {
  max-width: 960px;
  margin: 0 auto;
  padding: 32px 24px 48px;
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px;
  margin-bottom: 18px;
  box-shadow: 0 18px 40px rgba(15, 23, 42, 0.3);
}
.h1 {
  font-size: 26px;
  margin: 0 0 8px;
}
.subtitle {
  color: var(--muted);
  margin: 0 0 20px;
}
.table {
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
}
.table th,
.table td {
  border-bottom: 1px solid var(--border);
  padding: 10px 8px;
  text-align: left;
}
.table th { color: var(--muted); font-weight: 600; }
.bar {
  height: 18px;
  border-radius: 9px;
  background: #0b1120;
  overflow: hidden;
  border: 1px solid #1e293b;
}
.bar-inner {
  height: 100%;
  display: flex;
}
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  background: #0b1120;
  border: 1px solid var(--border);
  color: var(--muted);
  font-size: 12px;
  margin-left: 6px;
}
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 14px;
  margin-top: 10px;
  color: var(--muted);
  font-size: 12px;
}
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i {
  width: 10px;
  height: 10px;
  border-radius: 2px;
  display: inline-block;
}
.note { color: var(--muted); font-size: 12px; margin-top: 6px; }
"""

    sections_seen: Dict[str, str] = {}
    for bar in bars:
        for section in bar["sections"].keys():
            sections_seen[section] = _color_for_section(section)

    ordered_sections = [
        "system",
        "tools",
        "messages.user",
        "messages.assistant",
        "messages.tool",
        "messages.other",
        "prompt",
        "input",
        "reserved",
    ]

    def render_bar(sections: Dict[str, int]) -> str:
        total = sum(sections.values())
        if total <= 0:
            return ""
        parts = []
        for key in ordered_sections:
            if key not in sections:
                continue
            value = sections[key]
            width = (value / context_window) * 100 if context_window else 0
            color = _color_for_section(key)
            parts.append(
                f"<span style='width:{width:.2f}%;background:{color}' title='{key}: {value}'></span>"
            )
        return "".join(parts)

    rows_html = "".join(
        "<tr>"
        f"<td>{row['name']}</td>"
        f"<td>{row['prompt']}</td>"
        f"<td>{row['reserved']}</td>"
        f"<td>{row['total']}</td>"
        f"<td>{row['percent'] if row['percent'] is not None else 'n/a'}</td>"
        f"<td>{row['remaining'] if row['remaining'] is not None else 'n/a'}</td>"
        f"<td>{row['latency']:.1f} ms</td>"
        "</tr>"
        for row in rows
    )

    bars_html = "".join(
        "<div class='card'>"
        f"<div><strong>{bar['name']}</strong>"
        f"<span class='badge'>window {context_window}</span></div>"
        "<div class='bar'><div class='bar-inner'>"
        f"{render_bar(bar['sections'])}" 
        "</div></div>"
        "</div>"
        for bar in bars
    )

    legend_html = "".join(
        f"<span><i style='background:{color}'></i>{section}</span>"
        for section, color in sections_seen.items()
    )

    html = f"""<!doctype html>
<html lang='en'>
<head>
<meta charset='utf-8' />
<meta name='viewport' content='width=device-width,initial-scale=1' />
<title>ContextViz Analysis</title>
<style>{css}</style>
</head>
<body>
<div class='wrapper'>
  <div class='card'>
    <div class='h1'>Context window comparison</div>
    <p class='subtitle'>Visualizing prompt size impact from simple prompts, skills, and agents/tools.</p>
    <table class='table'>
      <thead>
        <tr>
          <th>Scenario</th>
          <th>Prompt tokens</th>
          <th>Reserved</th>
          <th>Total</th>
          <th>Usage %</th>
          <th>Remaining</th>
          <th>Est. latency</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
    <div class='note'>Latency is a linear estimate using {tps} tokens/sec. Real latency varies by model and provider.</div>
  </div>
  {bars_html}
  <div class='card'>
    <strong>Legend</strong>
    <div class='legend'>
      {legend_html}
    </div>
  </div>
</div>
</body>
</html>"""

    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(html)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare context window usage for simple prompts vs skills vs agents/tools."
    )
    parser.add_argument("--model", default="gpt-4.1", help="Model name for tiktoken encoding.")
    parser.add_argument("--context-window", type=int, default=128000)
    parser.add_argument("--task", default=None, help="User task prompt text.")
    parser.add_argument("--task-file", default=None, help="Path to a text file for the task prompt.")
    parser.add_argument("--skills-file", default=None, help="Path to skills.md to include in system prompt.")
    parser.add_argument("--agents-file", default=None, help="Path to agents/AGENTS.md to include.")
    parser.add_argument("--tools-file", default=None, help="Path to tools JSON list.")
    parser.add_argument("--reserved-tokens", type=int, default=512)
    parser.add_argument("--tps", type=float, default=200.0, help="Assumed tokens/sec for latency estimate.")
    parser.add_argument("--out-dir", default=os.path.join("analysis", "out"))
    parser.add_argument("--no-html", action="store_true")
    args = parser.parse_args()

    task_text = _read_text(args.task_file) if args.task_file else (args.task or DEFAULT_TASK)
    skills_text = _read_text(args.skills_file) or DEFAULT_SKILLS
    agents_text = _read_text(args.agents_file) or DEFAULT_AGENTS
    tools = _load_tools(args.tools_file) or DEFAULT_TOOLS

    simple_payload = _make_payload(
        system_text="You are a concise assistant.",
        user_text=task_text,
        model=args.model,
        context_window=args.context_window,
        reserved_tokens=args.reserved_tokens,
    )
    skills_payload = _make_payload(
        system_text="You are a concise assistant.\n\n" + skills_text,
        user_text=task_text,
        model=args.model,
        context_window=args.context_window,
        reserved_tokens=args.reserved_tokens,
    )
    agents_tools_payload = _make_payload(
        system_text="You are a concise assistant.\n\n" + agents_text,
        user_text=task_text,
        model=args.model,
        context_window=args.context_window,
        tools=tools,
        reserved_tokens=args.reserved_tokens,
    )

    reports_raw = {
        "Simple prompt": analyze_payload(simple_payload, model=args.model),
        "With skills.md": analyze_payload(skills_payload, model=args.model),
        "With agents + tools": analyze_payload(agents_tools_payload, model=args.model),
    }
    reports = {name: report_to_dict(report) for name, report in reports_raw.items()}

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "context_comparison.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(reports, handle, indent=2, ensure_ascii=True)

    print("Context window comparison\n")
    for name, report in reports_raw.items():
        data = reports[name]
        total = data["total_tokens"]
        latency = _estimate_latency_ms(total, args.tps)
        data["estimated_latency_ms"] = round(latency, 1)
        print(f"== {name} ==")
        print(render_report(report, bar_width=48, show_sections=True, color=False))
        print(f"Estimated latency (linear): {latency:.1f} ms\n")

    if not args.no_html:
        html_path = os.path.join(args.out_dir, "context_comparison.html")
        _render_html_report(reports, html_path, args.context_window, args.tps)
        print(f"HTML report written to: {html_path}")

    print(f"JSON report written to: {json_path}")


if __name__ == "__main__":
    main()
