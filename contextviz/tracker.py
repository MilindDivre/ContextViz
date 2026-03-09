from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import tiktoken


@dataclass
class ContextReport:
    counts: Dict[str, int]
    total: int
    reserved: int = 0
    context_window: int = 0
    model: Optional[str] = None


def get_encoder(model: Optional[str]) -> tiktoken.Encoding:
    if model:
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            pass
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, encoder: tiktoken.Encoding) -> int:
    if not text:
        return 0
    return len(encoder.encode(text))


def _json_text(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return str(value)


def _looks_like_messages(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    for item in value:
        if isinstance(item, dict) and "role" in item:
            return True
    return False


def extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "ignore")
    if isinstance(value, list):
        parts = [extract_text(v) for v in value]
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        if "text" in value and isinstance(value.get("text"), str):
            return value["text"]
        if "input_text" in value and isinstance(value.get("input_text"), str):
            return value["input_text"]
        if "content" in value:
            return extract_text(value.get("content"))
        return _json_text(value)
    return str(value)


def _add_count(counts: Dict[str, int], key: str, text: str, encoder: tiktoken.Encoding) -> None:
    counts[key] = counts.get(key, 0) + count_tokens(text, encoder)


def _iter_messages(messages: Any) -> Iterable[Dict[str, Any]]:
    if not messages:
        return []
    if isinstance(messages, list):
        for item in messages:
            if isinstance(item, dict):
                yield item
            else:
                yield {"role": "other", "content": item}
    else:
        yield {"role": "other", "content": messages}


def analyze_payload(payload: Dict[str, Any], model: Optional[str] = None) -> ContextReport:
    encoder = get_encoder(model or payload.get("model"))
    counts: Dict[str, int] = {}

    system_field = payload.get("system")
    if system_field:
        _add_count(counts, "system", extract_text(system_field), encoder)

    instructions_field = payload.get("instructions")
    if instructions_field:
        _add_count(counts, "system", extract_text(instructions_field), encoder)

    tools_field = payload.get("tools")
    if tools_field:
        if isinstance(tools_field, list):
            for tool in tools_field:
                _add_count(counts, "tools", _json_text(tool), encoder)
        else:
            _add_count(counts, "tools", _json_text(tools_field), encoder)

    messages = payload.get("messages")
    input_field = payload.get("input")
    if not messages and _looks_like_messages(input_field):
        messages = input_field

    for msg in _iter_messages(messages):
        role = str(msg.get("role", "other"))
        content = msg.get("content")
        text = extract_text(content)
        if role == "system":
            _add_count(counts, "system", text, encoder)
        elif role == "user":
            _add_count(counts, "messages.user", text, encoder)
        elif role == "assistant":
            _add_count(counts, "messages.assistant", text, encoder)
        elif role == "tool":
            _add_count(counts, "messages.tool", text, encoder)
        else:
            _add_count(counts, "messages.other", text, encoder)

    if input_field and not messages:
        _add_count(counts, "input", extract_text(input_field), encoder)

    prompt_field = payload.get("prompt")
    if prompt_field:
        _add_count(counts, "prompt", extract_text(prompt_field), encoder)

    total = sum(counts.values())
    reserved = int(
        payload.get("max_tokens")
        or payload.get("max_output_tokens")
        or payload.get("max_completion_tokens")
        or 0
    )
    context_window = int(payload.get("context_window") or os.getenv("CONTEXTVIZ_WINDOW") or 0)

    return ContextReport(
        counts=counts,
        total=total,
        reserved=reserved,
        context_window=context_window,
        model=model or payload.get("model"),
    )


def report_to_dict(report: ContextReport, include_sections: bool = True) -> Dict[str, Any]:
    total = report.total + report.reserved
    data: Dict[str, Any] = {
        "model": report.model or "unknown",
        "context_window": report.context_window or None,
        "prompt_tokens": report.total,
        "reserved_tokens": report.reserved,
        "total_tokens": total,
    }
    if report.context_window:
        data["remaining_tokens"] = report.context_window - total
        if report.context_window > 0:
            data["usage_percent"] = round((total / report.context_window) * 100, 2)
    if include_sections:
        data["sections"] = dict(report.counts)
    return data


def diff_reports(before: ContextReport, after: ContextReport) -> Dict[str, Any]:
    section_keys = set(before.counts) | set(after.counts)
    section_delta = {key: after.counts.get(key, 0) - before.counts.get(key, 0) for key in section_keys}
    before_total = before.total + before.reserved
    after_total = after.total + after.reserved
    before_window = before.context_window
    after_window = after.context_window
    before_block = {
        "prompt_tokens": before.total,
        "reserved_tokens": before.reserved,
        "total_tokens": before_total,
    }
    after_block = {
        "prompt_tokens": after.total,
        "reserved_tokens": after.reserved,
        "total_tokens": after_total,
    }
    if before_window:
        before_block["remaining_tokens"] = before_window - before_total
    if after_window:
        after_block["remaining_tokens"] = after_window - after_total

    delta: Dict[str, Any] = {
        "prompt_tokens": after.total - before.total,
        "reserved_tokens": after.reserved - before.reserved,
        "total_tokens": after_total - before_total,
        "sections": section_delta,
        "before": before_block,
        "after": after_block,
    }
    if before_window or after_window:
        delta["context_window"] = after_window - before_window
        if before_window:
            delta["remaining_tokens_before"] = before_window - before_total
        if after_window:
            delta["remaining_tokens_after"] = after_window - after_total
    return delta


def diff_payloads(
    before: Dict[str, Any],
    after: Dict[str, Any],
    model: Optional[str] = None,
) -> Dict[str, Any]:
    before_report = analyze_payload(before, model=model)
    after_report = analyze_payload(after, model=model)
    return diff_reports(before_report, after_report)


def _format_percent(value: int, total: int) -> str:
    if total <= 0:
        return "n/a"
    return f"{(value / total) * 100:5.1f}%"


def _render_bar(value: int, total: int, width: int) -> str:
    if total <= 0:
        return "-" * width
    filled = int(round((value / total) * width))
    filled = max(0, min(width, filled))
    return "#" * filled + "-" * (width - filled)

_ANSI = {
    "reset": "\x1b[0m",
    "dim": "\x1b[2m",
    "red": "\x1b[31m",
    "green": "\x1b[32m",
    "yellow": "\x1b[33m",
    "blue": "\x1b[34m",
    "magenta": "\x1b[35m",
    "cyan": "\x1b[36m",
    "white": "\x1b[37m",
    "bright_black": "\x1b[90m",
}

_PALETTE = {
    "system": "cyan",
    "tools": "yellow",
    "messages.user": "green",
    "messages.assistant": "blue",
    "messages.tool": "red",
    "messages.other": "white",
    "prompt": "blue",
    "input": "green",
    "reserved": "bright_black",
}


def _colorize(text: str, color: str, enable: bool) -> str:
    if not enable:
        return text
    code = _ANSI.get(color, "")
    reset = _ANSI["reset"]
    return f"{code}{text}{reset}"


def _segment_lengths(segments: List[Tuple[str, int]], scale_total: int, width: int) -> Dict[str, int]:
    if scale_total <= 0 or width <= 0:
        return {name: 0 for name, _ in segments}

    raw = [(name, (count / scale_total) * width) for name, count in segments]
    base = {name: int(val) for name, val in raw}
    used = sum(base.values())
    remainder = max(0, min(width, width - used))

    if remainder:
        frac = sorted(raw, key=lambda item: item[1] - int(item[1]), reverse=True)
        for i in range(remainder):
            name, _ = frac[i % len(frac)]
            base[name] += 1

    return base


def _render_segment_bar(
    report: ContextReport,
    width: int,
    color: bool,
) -> str:
    window = report.context_window or report.total + report.reserved
    expected = report.total + report.reserved
    expected = max(0, expected)
    window = max(1, window)

    sections = []
    for key in (
        "system",
        "tools",
        "messages.user",
        "messages.assistant",
        "messages.tool",
        "messages.other",
        "prompt",
        "input",
    ):
        count = report.counts.get(key, 0)
        if count:
            sections.append((key, count))

    if report.reserved:
        sections.append(("reserved", report.reserved))

    lengths = _segment_lengths(sections, window, width)
    expected_len = min(width, sum(lengths.values()))
    bar_parts: List[str] = []
    for key, _ in sections:
        seg_len = lengths.get(key, 0)
        if seg_len <= 0:
            continue
        color_name = _PALETTE.get(key, "white")
        bar_parts.append(_colorize("#" * seg_len, color_name, color))

    remaining = max(0, width - expected_len)
    if remaining:
        bar_parts.append(_colorize("-" * remaining, "dim", color))

    return "".join(bar_parts)


def render_report(
    report: ContextReport,
    bar_width: int = 40,
    show_sections: bool = True,
    color: bool = False,
) -> str:
    lines: List[str] = []
    model = report.model or "unknown"
    window = report.context_window
    reserved = report.reserved
    expected = report.total + reserved

    lines.append(f"ContextViz model={model} window={window or 'n/a'}")

    if window > 0:
        bar = _render_segment_bar(report, bar_width, color)
        pct = _format_percent(expected, window)
        lines.append(
            f"[{bar}] {expected}/{window} ({pct}) prompt={report.total} reserved={reserved}"
        )
        remaining = window - expected
        lines.append(f"remaining={remaining}")
    else:
        lines.append(f"prompt={report.total} reserved={reserved}")

    if show_sections and report.counts:
        lines.append("sections:")
        for key in sorted(report.counts.keys()):
            val = report.counts[key]
            color_name = _PALETTE.get(key, "white")
            label = _colorize(key, color_name, color)
            lines.append(f"  {label}: {val}")

        legend_items = []
        for key in (
            "system",
            "tools",
            "messages.user",
            "messages.assistant",
            "messages.tool",
            "messages.other",
            "prompt",
            "input",
        ):
            if key in report.counts:
                legend_items.append(_colorize(key, _PALETTE.get(key, "white"), color))
        if reserved:
            legend_items.append(_colorize("reserved", _PALETTE.get("reserved", "white"), color))
        if legend_items:
            lines.append("legend: " + " | ".join(legend_items))

    return "\n".join(lines)
