from contextviz import analyze_payload, diff_payloads, report_to_dict


def test_analyze_payload_basic_counts():
    payload = {
        "model": "gpt-4.1",
        "system": "You are helpful.",
        "messages": [{"role": "user", "content": "Hello there."}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 12,
        "context_window": 100,
    }

    report = analyze_payload(payload)
    assert report.total == sum(report.counts.values())
    assert report.counts.get("system", 0) > 0
    assert report.counts.get("messages.user", 0) > 0
    assert report.counts.get("tools", 0) > 0
    assert report.reserved == 12


def test_analyze_payload_input_messages():
    payload = {
        "model": "gpt-4.1",
        "input": [{"role": "user", "content": "Hello via input."}],
    }

    report = analyze_payload(payload)
    assert report.counts.get("messages.user", 0) > 0
    assert "input" not in report.counts


def test_analyze_payload_instructions():
    payload = {"model": "gpt-4.1", "instructions": "Follow the style guide."}
    report = analyze_payload(payload)
    assert report.counts.get("system", 0) > 0


def test_report_to_dict_has_usage_fields():
    payload = {
        "model": "gpt-4.1",
        "messages": [{"role": "user", "content": "Hello there."}],
        "max_tokens": 5,
        "context_window": 100,
    }
    report = analyze_payload(payload)
    data = report_to_dict(report)
    assert data["context_window"] == 100
    assert "remaining_tokens" in data
    assert "usage_percent" in data


def test_diff_payloads_includes_before_after_remaining():
    before = {
        "model": "gpt-4.1",
        "messages": [{"role": "user", "content": "Hi."}],
        "context_window": 100,
    }
    after = {
        "model": "gpt-4.1",
        "messages": [{"role": "user", "content": "Hi there."}],
        "context_window": 100,
    }

    delta = diff_payloads(before, after)
    assert "before" in delta
    assert "after" in delta
    assert "remaining_tokens" in delta["before"]
    assert "remaining_tokens" in delta["after"]
    assert delta["total_tokens"] == (
        delta["after"]["total_tokens"] - delta["before"]["total_tokens"]
    )
