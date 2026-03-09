"""Example: OpenAI SDK usage with ContextViz.

Set OPENAI_API_KEY in your environment before running.
"""

from __future__ import annotations

import os
from pathlib import Path

from contextviz import wrap_callable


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


def _main() -> None:
    _load_env()
    # Try the newer OpenAI SDK first; fall back to legacy if needed.
    try:
        from openai import OpenAI  # type: ignore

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

        resp = wrapped(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain this in 3 bullets. Indian Technology Industry."},
            ],
            max_tokens=256,
        )
        print(resp.choices[0].message.content)
        return
    except Exception:
        pass

    # import openai  # type: ignore

    # api_key = os.getenv("OPENAI_API_KEY")
    # if not api_key:
    #     raise SystemExit("Set OPENAI_API_KEY in your environment.")

    # openai.api_key = api_key
    # wrapped = wrap_callable(
    #     openai.ChatCompletion.create,
    #     context_window=128000,
    #     model="gpt-4.1",
    #     color=True,
    # )

    # resp = wrapped(
    #     model="gpt-4.1",
    #     messages=[
    #         {"role": "system", "content": "You are a helpful assistant."},
    #         {"role": "user", "content": "Explain this in 3 bullets. Indian Technology Industry."},
    #     ],
    #     max_tokens=256,
    # )
    # print(resp["choices"][0]["message"]["content"])


if __name__ == "__main__":
    _main()
