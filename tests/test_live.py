import json
from urllib.request import urlopen

from contextviz import LiveContextServer, analyze_payload, wrap_callable


def test_live_server_state_endpoint():
    server = LiveContextServer(port=0)
    server.start()
    try:
        report = analyze_payload(
            {
                "model": "gpt-4.1",
                "messages": [{"role": "system", "content": "You are a helper."}],
                "max_tokens": 16,
                "context_window": 1000,
            }
        )
        server.publish(report, label="test-call")

        with urlopen(server.url + "/api/state") as response:
            body = response.read().decode("utf-8")
        data = json.loads(body)

        assert data["latest"]["label"] == "test-call"
        assert data["latest"]["report"]["model"] == "gpt-4.1"
        assert len(data["history"]) == 1
        assert data["latest_breakdown"]
    finally:
        server.stop()


def test_wrap_callable_publishes_to_live_server():
    seen = {"published": 0}

    class StubLive:
        def start(self):
            return self

        def publish(self, report, label=None, stage="prompt_estimate", response_usage=None):
            seen["published"] += 1
            seen["label"] = label
            seen["tokens"] = report.total + report.reserved
            seen["stage"] = stage
            seen["response_usage"] = response_usage

    def fake_call(**kwargs):
        return {
            "ok": True,
            "kwargs": kwargs,
            "usage": {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16},
        }

    wrapped = wrap_callable(
        fake_call,
        context_window=1000,
        model="gpt-4.1",
        live_server=StubLive(),
    )
    result = wrapped(messages=[{"role": "user", "content": "hello"}], max_tokens=8)

    assert result["ok"] is True
    assert seen["published"] == 2
    assert seen["stage"] == "after_response"
    assert seen["tokens"] > 0
    assert seen["response_usage"]["output_tokens"] == 4
