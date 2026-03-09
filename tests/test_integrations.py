from contextviz import (
    ContextVizLangChainCallbackHandler,
    LiveContextServer,
    instrument_openai_client,
)


def test_instrument_openai_client_wraps_methods():
    class ChatCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            return {"usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}}

    class Responses:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            return {"usage": {"input_tokens": 10, "output_tokens": 7, "total_tokens": 17}}

    class Client:
        pass

    client = Client()
    client.chat = type("Chat", (), {"completions": ChatCompletions()})()
    client.responses = Responses()
    live = LiveContextServer(port=0, auto_start=True)
    try:
        instrument_openai_client(client, context_window=2000, model="gpt-4.1", live_server=live)
        client.chat.completions.create(messages=[{"role": "user", "content": "hello"}], max_tokens=10)
        client.responses.create(input="hello", max_output_tokens=10)

        state = live._snapshot()
        assert state["latest"] is not None
        assert len(state["history"]) >= 4
    finally:
        live.stop()


def test_langchain_callback_publishes_prompt_and_response_usage():
    class StubLive:
        def __init__(self):
            self.items = []

        def start(self):
            return self

        def publish(self, report, label=None, stage="prompt_estimate", response_usage=None):
            self.items.append(
                {
                    "label": label,
                    "stage": stage,
                    "report_total": report.total + report.reserved,
                    "response_usage": response_usage,
                }
            )

    class Msg:
        def __init__(self, role, content):
            self.type = role
            self.content = content

    live = StubLive()
    handler = ContextVizLangChainCallbackHandler(
        live_server=live,
        context_window=4096,
        model="gpt-4.1",
        label="graph-test",
    )

    run_id = "r1"
    handler.on_chat_model_start(
        {},
        [[Msg("system", "Rules"), Msg("human", "Task goes here")]],
        run_id=run_id,
    )
    handler.on_llm_end(
        {"llm_output": {"token_usage": {"prompt_tokens": 55, "completion_tokens": 22, "total_tokens": 77}}},
        run_id=run_id,
    )

    assert len(live.items) == 2
    assert live.items[0]["stage"] == "prompt_estimate"
    assert live.items[1]["stage"] == "after_response"
    assert live.items[1]["response_usage"]["output_tokens"] == 22
