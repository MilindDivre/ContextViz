from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .tracker import analyze_payload, render_report, report_to_dict


def _load_payload(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _iter_jsonl(path: str) -> Iterable[Tuple[str, Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            yield (f"line:{idx}", json.loads(line))


def _iter_dir(path: str, pattern: str, recursive: bool) -> Iterable[Tuple[str, Dict[str, Any]]]:
    root = Path(path)
    if recursive:
        entries = root.rglob(pattern)
    else:
        entries = root.glob(pattern)
    for entry in entries:
        if entry.is_file():
            yield (str(entry), _load_payload(str(entry)))


def _summarize_reports(reports: List[Tuple[str, Any]]) -> Dict[str, Any]:
    totals = [rep.total + rep.reserved for _, rep in reports]
    prompts = [rep.total for _, rep in reports]
    reserved = [rep.reserved for _, rep in reports]
    windows = [rep.context_window for _, rep in reports if rep.context_window]
    remaining = []
    for _, rep in reports:
        if rep.context_window:
            remaining.append(rep.context_window - (rep.total + rep.reserved))

    def _stats(values: List[int]) -> Optional[Dict[str, float]]:
        if not values:
            return None
        return {
            "min": int(min(values)),
            "max": int(max(values)),
            "avg": round(sum(values) / len(values), 2),
        }

    summary: Dict[str, Any] = {
        "items": len(reports),
        "prompt_tokens": _stats(prompts),
        "reserved_tokens": _stats(reserved),
        "total_tokens": _stats(totals),
    }
    if windows:
        summary["context_window"] = _stats(windows)
    if remaining:
        summary["remaining_tokens"] = _stats(remaining)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show context usage for payload JSON files.")
    parser.add_argument("input", help="Path to a JSON/JSONL payload file or a directory.")
    parser.add_argument("--context-window", type=int, default=0, help="Context window size.")
    parser.add_argument("--model", default=None, help="Model name for tokenizer selection.")
    parser.add_argument("--bar-width", type=int, default=40, help="Progress bar width.")
    parser.add_argument("--no-sections", action="store_true", help="Hide section breakdown.")
    parser.add_argument("--json", action="store_true", help="Emit a JSON report.")
    parser.add_argument("--recursive", action="store_true", help="Recurse when input is a directory.")
    parser.add_argument("--pattern", default="*.json", help="Glob pattern for directory input.")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="For batch input, show only the summary.",
    )
    parser.add_argument("--color", action="store_true", help="Force color output.")
    parser.add_argument("--no-color", action="store_true", help="Disable color output.")
    args = parser.parse_args(argv)

    if args.color and args.no_color:
        raise SystemExit("Choose --color or --no-color, not both.")
    if args.color:
        use_color = True
    elif args.no_color:
        use_color = False
    else:
        use_color = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

    input_path = Path(args.input)
    batch_entries: Optional[Iterable[Tuple[str, Dict[str, Any]]]] = None
    if input_path.is_dir():
        batch_entries = _iter_dir(str(input_path), args.pattern, args.recursive)
    elif input_path.suffix.lower() == ".jsonl":
        batch_entries = _iter_jsonl(str(input_path))

    if batch_entries is None:
        payload = _load_payload(args.input)
        if args.context_window:
            payload["context_window"] = args.context_window
        if args.model:
            payload["model"] = args.model

        report = analyze_payload(payload, model=args.model)
        if args.json:
            payload = report_to_dict(report, include_sections=not args.no_sections)
            sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        else:
            text = render_report(
                report,
                bar_width=args.bar_width,
                show_sections=not args.no_sections,
                color=use_color,
            )
            sys.stdout.write(text + "\n")
        return 0

    reports: List[Tuple[str, Any]] = []
    for name, payload in batch_entries:
        if args.context_window:
            payload["context_window"] = args.context_window
        if args.model:
            payload["model"] = args.model
        reports.append((name, analyze_payload(payload, model=args.model)))

    summary = _summarize_reports(reports)

    if args.json:
        items = [
            {"name": name, **report_to_dict(rep, include_sections=not args.no_sections)}
            for name, rep in reports
        ]
        payload = {"summary": summary, "items": items}
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 0

    if not args.summary_only:
        for name, report in reports:
            total = report.total + report.reserved
            window = report.context_window or 0
            remaining = window - total if window else "n/a"
            sys.stdout.write(
                f"{name}: prompt={report.total} reserved={report.reserved} "
                f"total={total} window={window or 'n/a'} remaining={remaining}\n"
            )

    sys.stdout.write("batch summary:\n")
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
