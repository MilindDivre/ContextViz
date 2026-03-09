from __future__ import annotations

import sys
from typing import Any, Callable, Dict, Optional, Tuple

from .live import LiveContextServer
from .tracker import analyze_payload, render_report


def _payload_from_args_kwargs(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    if kwargs:
        return dict(kwargs)
    if not args:
        return {}
    first = args[0]
    if isinstance(first, dict):
        return dict(first)
    model_dump = getattr(first, "model_dump", None)
    if callable(model_dump):
        try:
            data = model_dump(exclude_none=True)
            if isinstance(data, dict):
                return data
        except TypeError:
            data = model_dump()
            if isinstance(data, dict):
                return data
    return {}


def _extract_response_usage(resp: Any) -> Dict[str, Optional[int]]:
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
    if input_tokens is None:
        input_tokens = pick(usage, "prompt_tokens")
    output_tokens = pick(usage, "output_tokens")
    if output_tokens is None:
        output_tokens = pick(usage, "completion_tokens")
    total_tokens = pick(usage, "total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def wrap_callable(
    call_fn: Callable[..., Any],
    context_window: Optional[int] = None,
    model: Optional[str] = None,
    bar_width: int = 40,
    show_sections: bool = True,
    color: Optional[bool] = None,
    output=None,
    live_server: Optional[LiveContextServer] = None,
    live_label: Optional[str] = None,
) -> Callable[..., Any]:
    """Wrap an LLM call and print a context usage report before invoking it."""

    def wrapped(*args, **kwargs):
        payload = _payload_from_args_kwargs(args, kwargs)
        if context_window:
            payload["context_window"] = context_window
        if model and "model" not in payload:
            payload["model"] = model

        report = analyze_payload(payload, model=model)
        out = output or sys.stderr
        use_color = color
        if use_color is None:
            use_color = hasattr(out, "isatty") and out.isatty()
        text = render_report(
            report,
            bar_width=bar_width,
            show_sections=show_sections,
            color=bool(use_color),
        )

        out.write("\r" + text + "\n")
        out.flush()
        if live_server is not None:
            live_server.start()
            live_server.publish(
                report,
                label=live_label or payload.get("model") or "call",
                stage="prompt_estimate",
            )

        response = call_fn(*args, **kwargs)
        if live_server is not None:
            live_server.publish(
                report,
                label=live_label or payload.get("model") or "call",
                stage="after_response",
                response_usage=_extract_response_usage(response),
            )

        return response

    return wrapped
