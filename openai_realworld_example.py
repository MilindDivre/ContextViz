"""Real-world style OpenAI SDK usage with ContextViz.

Set OPENAI_API_KEY in your environment before running.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from contextviz import analyze_payload, diff_payloads, report_to_dict, wrap_callable


def _load_env() -> None:
    env_path = Path(__file__).with_name(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _make_payload(user_message: str) -> dict:
    return {
        "model": "gpt-4.1",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a concise product analyst. "
                    "Answer with short bullets and cite evidence from the prompt."
                ),
            },
            {
                "role": "user",
                "content": (
                    "We are launching an AI assistant inside a shopping app. "
                    "Provide 3 onboarding tips and 2 risks."
                ),
            },
            {"role": "user", "content": user_message},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_policy",
                    "description": "Fetches a policy snippet by id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"policy_id": {"type": "string"}},
                        "required": ["policy_id"],
                    },
                },
            }
        ],
        "max_tokens": 400,
        "context_window": 128000,
    }


def _main() -> None:
    _load_env()

    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise SystemExit(f"OpenAI SDK not installed: {exc}")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY in your environment.")

    client = OpenAI(api_key=api_key)
    wrapped = wrap_callable(
        client.chat.completions.create,
        context_window=128000,
        model="gpt-4.1",
        color=True,
    )

    payload_before = _make_payload("Summarize the feature rollout plan.")
    payload_after = _make_payload(
        "Summarize the feature rollout plan and include a short timeline."
    )

    print("Calling model with ContextViz report:\n")
    resp = wrapped(**payload_after)
    print(resp.choices[0].message.content)

    print("\nJSON usage report:")
    report = analyze_payload(payload_after, model=payload_after.get("model"))
    print(json.dumps(report_to_dict(report), indent=2, sort_keys=True))

    print("\nDiff payloads (before vs after):")
    print(json.dumps(diff_payloads(payload_before, payload_after), indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
