from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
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


def _load_env() -> None:
    env_path = Path(ROOT_DIR).joinpath(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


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


def _extract_output_text(resp: Any) -> str:
    if resp is None:
        return ""
    text = getattr(resp, "output_text", None)
    if isinstance(text, str):
        return text
    if isinstance(resp, dict):
        if isinstance(resp.get("output_text"), str):
            return resp["output_text"]
        output = resp.get("output")
    else:
        output = getattr(resp, "output", None)
    if isinstance(output, list):
        parts: List[str] = []
        for item in output:
            item_type = getattr(item, "type", None) or item.get("type") if isinstance(item, dict) else None
            if item_type == "message":
                content = getattr(item, "content", None) or item.get("content")
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "output_text":
                            parts.append(block.get("text", ""))
            elif item_type == "output_text":
                text_block = getattr(item, "text", None) or item.get("text")
                if isinstance(text_block, str):
                    parts.append(text_block)
        return "\n".join(p for p in parts if p)
    return ""


def _extract_usage(resp: Any) -> Dict[str, Optional[int]]:
    usage = getattr(resp, "usage", None)
    if usage is None and isinstance(resp, dict):
        usage = resp.get("usage")
    if usage is None:
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}

    def pick(obj: Any, name: str) -> Optional[int]:
        if hasattr(obj, name):
            return getattr(obj, name)
        if isinstance(obj, dict):
            return obj.get(name)
        return None

    input_tokens = pick(usage, "input_tokens")
    output_tokens = pick(usage, "output_tokens")
    total_tokens = pick(usage, "total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _make_payload(
    instructions: str,
    user_text: str,
    model: str,
    context_window: int,
    tools: Optional[List[Dict[str, Any]]] = None,
    reserved_tokens: int = 512,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "instructions": instructions,
        "input": user_text,
        "max_output_tokens": reserved_tokens,
        "context_window": context_window,
    }
    if tools:
        payload["tools"] = tools
    return payload


def _normalize_tools_for_responses(tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    if not tools:
        return None
    normalized: List[Dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and "function" in tool:
            fn = tool.get("function") or {}
            normalized.append(
                {
                    "type": "function",
                    "name": fn.get("name"),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {"type": "object"}),
                }
            )
        else:
            normalized.append(tool)
    return normalized


def _run_scenario(
    client: Any,
    name: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    print(f"== {name} ==")
    report = analyze_payload(payload, model=payload.get("model"))
    print(render_report(report, bar_width=48, show_sections=True, color=False))
    start = time.perf_counter()
    api_payload = dict(payload)
    api_payload.pop("context_window", None)
    if "tools" in api_payload:
        api_payload["tools"] = _normalize_tools_for_responses(api_payload.get("tools"))
    response = client.responses.create(**api_payload)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    output_text = _extract_output_text(response)
    usage = _extract_usage(response)
    print(f"Response time: {elapsed_ms:.1f} ms")
    if usage.get("total_tokens"):
        print(
            "Usage: "
            f"input={usage.get('input_tokens')} "
            f"output={usage.get('output_tokens')} "
            f"total={usage.get('total_tokens')}"
        )
    preview = output_text.strip().replace("\n", " ")[:240]
    if preview:
        print(f"Output preview: {preview}\n")
    else:
        print("Output preview: (empty)\n")
    return {
        "name": name,
        "payload": payload,
        "context_report": report_to_dict(report),
        "response_time_ms": round(elapsed_ms, 1),
        "usage": usage,
        "output_preview": preview,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live OpenAI API comparison for simple vs skills vs agents+tools."
    )
    parser.add_argument("--model", default="gpt-4.1", help="Model name.")
    parser.add_argument("--context-window", type=int, default=128000)
    parser.add_argument("--task", default=None, help="User task prompt text.")
    parser.add_argument("--task-file", default=None, help="Path to a text file for the task prompt.")
    parser.add_argument("--skills-file", default=os.path.join("analysis", "SKILLS.md"))
    parser.add_argument("--agents-file", default=os.path.join("analysis", "AGENTS.md"))
    parser.add_argument("--tools-file", default=os.path.join("analysis", "tools.json"))
    parser.add_argument("--reserved-tokens", type=int, default=512)
    parser.add_argument("--out-dir", default=os.path.join("analysis", "out"))
    args = parser.parse_args()

    _load_env()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY in your environment.")

    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise SystemExit(f"OpenAI SDK not available: {exc}")

    task_text = _read_text(args.task_file) if args.task_file else (args.task or DEFAULT_TASK)
    skills_text = _read_text(args.skills_file) or ""
    agents_text = _read_text(args.agents_file) or ""
    tools = _load_tools(args.tools_file)

    client = OpenAI(api_key=api_key)

    simple_payload = _make_payload(
        instructions="You are a concise assistant.",
        user_text=task_text,
        model=args.model,
        context_window=args.context_window,
        reserved_tokens=args.reserved_tokens,
    )
    skills_payload = _make_payload(
        instructions="You are a concise assistant.\n\n" + skills_text,
        user_text=task_text,
        model=args.model,
        context_window=args.context_window,
        reserved_tokens=args.reserved_tokens,
    )
    agents_tools_payload = _make_payload(
        instructions="You are a concise assistant.\n\n" + agents_text,
        user_text=task_text,
        model=args.model,
        context_window=args.context_window,
        tools=tools,
        reserved_tokens=args.reserved_tokens,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    results = {
        "Simple prompt": _run_scenario(client, "Simple prompt", simple_payload),
        "With skills.md": _run_scenario(client, "With skills.md", skills_payload),
        "With agents + tools": _run_scenario(client, "With agents + tools", agents_tools_payload),
    }

    out_path = os.path.join(args.out_dir, "live_comparison.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=True)

    print(f"Live results written to: {out_path}")


if __name__ == "__main__":
    main()
