# ContextViz

ContextViz is a small Python wrapper that estimates prompt usage and shows a live progress bar for each LLM call.

## Install

```
pip install contextviz
```

From source:

```
pip install -e .
```

## Quick start (drop-in wrapper)

```python
from contextviz import LiveContextServer, wrap_callable

# Example: wrap any callable that accepts model/messages/tools like OpenAI.
live = LiveContextServer(port=8765, auto_start=True)
# Open http://127.0.0.1:8765 in another browser tab.

wrapped = wrap_callable(
    client.chat.completions.create,
    context_window=128000,
    model="gpt-4.1",
    live_server=live,
)

resp = wrapped(
    model="gpt-4.1",
    messages=[{"role": "system", "content": "You are a helper."},
              {"role": "user", "content": "Summarize this."}],
    tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
    max_tokens=512,
)
```

## Easier OpenAI setup (instrument whole client)

```python
from openai import OpenAI
from contextviz import instrument_openai_client, start_live_dashboard

client = OpenAI()
live = start_live_dashboard(port=8765)
print("Open", live.url)

instrument_openai_client(
    client,
    context_window=128000,
    model="gpt-4.1",
    live_server=live,
)

# Now normal SDK calls are tracked automatically.
client.chat.completions.create(
    model="gpt-4.1",
    messages=[{"role": "system", "content": "You are concise."}, {"role": "user", "content": "Hello"}],
    max_tokens=200,
)
```

## LangGraph / LangChain callback

Use this when executing an agent graph so each model step reports context usage:

```python
from contextviz import ContextVizLangChainCallbackHandler, start_live_dashboard

live = start_live_dashboard(port=8765)
handler = ContextVizLangChainCallbackHandler(
    live_server=live,
    context_window=128000,
    model="gpt-4.1",
    label="my-langgraph-agent",
)

# Pass `handler` as callback in your model/graph invocation config.
# Example pattern:
# graph.invoke(inputs, config={"callbacks": [handler]})
```

## Live browser dashboard

The dashboard gives a live view of context-window occupancy per call:

- total usage vs context window
- breakdown by `system`, `tools`, message roles, and reserved output tokens
- response output tokens after the call returns (`response.output`)
- rolling history of recent calls

Minimal setup:

```python
from contextviz import LiveContextServer, wrap_callable

live = LiveContextServer(port=8765, auto_start=True)
print("Open", live.url)

wrapped = wrap_callable(client.chat.completions.create, live_server=live)
```

## CLI usage

```powershell
python -m contextviz sample_payload.json
python -m contextviz sample_payload.json --json
python -m contextviz payloads.jsonl --summary-only
python -m contextviz payload_dir --pattern "*.json" --recursive
```

## Diff payloads (in-process)

```python
from contextviz import diff_payloads

delta = diff_payloads(payload_before, payload_after, model="gpt-4.1")
print(delta)
```

Example output:

```json
{
  "after": {
    "prompt_tokens": 120,
    "remaining_tokens": 0,
    "reserved_tokens": 0,
    "total_tokens": 120
  },
  "before": {
    "prompt_tokens": 0,
    "remaining_tokens": 0,
    "reserved_tokens": 0,
    "total_tokens": 0
  },
  "context_window": 0,
  "prompt_tokens": 120,
  "reserved_tokens": 0,
  "sections": {
    "messages.user": 120
  },
  "total_tokens": 120
}
```

## Notes

- Token counting uses `tiktoken` with `encoding_for_model` and falls back to `cl100k_base`.
- Set `CONTEXTVIZ_WINDOW` to avoid passing `context_window` everywhere.
- This tracks prompt usage and reserves output tokens when `max_tokens` or `max_output_tokens` is provided.
- Color output is enabled automatically on TTYs; use `--no-color` for the CLI or `color=False` in `wrap_callable`.
