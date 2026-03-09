import os
from pathlib import Path

from openai import OpenAI

from contextviz import (
    ContextVizLangChainCallbackHandler,
    LiveContextServer,
    wrap_callable,
)

# In-code toggle:
# Set to "openai" or "langgraph".
DEMO_MODE = "langgraph"


def load_env_file(path: str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def run_openai_demo(live: LiveContextServer, api_key: str) -> None:
    client = OpenAI(api_key=api_key)
    viz_context_window = int(os.getenv("CTXVIZ_WINDOW", "4096"))
    user_repeat = int(os.getenv("CTXVIZ_REPEAT", "40"))
    reserved_tokens = int(os.getenv("CTXVIZ_MAX_TOKENS", "900"))

    wrapped = wrap_callable(
        client.chat.completions.create,
        context_window=viz_context_window,
        model="gpt-4.1",
        live_server=live,
        live_label="demo-all-sections",
    )

    long_user_block = (
        "We are instrumenting a context window monitor for an agent runtime. "
        "Break down memory occupancy by category and discuss trade-offs. "
        "Include guidance about how system prompts, user turns, tool schemas, "
        "and completion length affect remaining context capacity. "
    ) * user_repeat

    response = wrapped(
        model="gpt-4.1",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise assistant. Respond with exactly 6 short bullet points."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Explain what happens to a prompt inside an LLM context window, "
                    "including system message and user message.\n\n"
                    + long_user_block
                ),
            },
        ],
        max_tokens=reserved_tokens,
    )

    print("\nAssistant output:\n")
    print(response.choices[0].message.content)

    usage = getattr(response, "usage", None)
    if usage is not None:
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        total_tokens = getattr(usage, "total_tokens", None)
        print(
            f"\nAPI usage: prompt_tokens={prompt_tokens}, "
            f"completion_tokens={completion_tokens}, total_tokens={total_tokens}"
        )

    print(
        f"\nViz settings: CTXVIZ_WINDOW={viz_context_window}, "
        f"CTXVIZ_REPEAT={user_repeat}, CTXVIZ_MAX_TOKENS={reserved_tokens}"
    )
    print("\nYou should now see these sections in the UI:")
    print("- system")
    print("- messages.user")
    print("- reserved")
    print("- response.output (after response returns)")
    print("- empty")


def run_langgraph_demo(live: LiveContextServer) -> None:
    viz_context_window = int(os.getenv("CTXVIZ_WINDOW", "4096"))
    model_name = os.getenv("CTXVIZ_MODEL", "gpt-4.1")
    try:
        from langchain_openai import ChatOpenAI  # type: ignore
        from langgraph.graph import END, START, StateGraph  # type: ignore
    except Exception as exc:
        raise SystemExit(
            "LangGraph mode needs `langgraph` and `langchain-openai` installed. "
            f"Install them, then rerun with CTXVIZ_MODE=langgraph. Details: {exc}"
        )

    handler = ContextVizLangChainCallbackHandler(
        live_server=live,
        context_window=viz_context_window,
        model=model_name,
        label="langgraph-demo",
    )
    llm = ChatOpenAI(model=model_name, temperature=0)

    def node(state: dict) -> dict:
        print("\n[LangGraph] node 'llm' started")
        response = llm.invoke(
            [
                ("system", "You are concise and technical."),
                ("human", state["input"]),
            ],
            config={"callbacks": [handler]},
        )
        print("[LangGraph] node 'llm' completed")
        return {"output": response.content}

    graph = StateGraph(dict)
    graph.add_node("llm", node)
    graph.add_edge(START, "llm")
    graph.add_edge("llm", END)
    app = graph.compile()

    result = app.invoke(
        {
            "input": (
                "Explain how system prompt size impacts context window and why trimming "
                "it can improve agent throughput."
            )
        }
    )
    print("\nLangGraph output:\n")
    print(result.get("output"))
    print(
        f"\nLangGraph mode active. Callback handler: ContextVizLangChainCallbackHandler, "
        f"window={viz_context_window}, model={model_name}"
    )


def main() -> None:
    load_env_file(".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not found in environment or .env")

    live = LiveContextServer(port=8765, auto_start=True)
    print("Open dashboard:", live.url)

    mode = os.getenv("CTXVIZ_MODE", DEMO_MODE).strip().lower()
    print("Mode:", mode)
    if mode == "langgraph":
        run_langgraph_demo(live)
    else:
        run_openai_demo(live, api_key)

    input("\nPress Enter to stop server...")
    live.stop()


if __name__ == "__main__":
    main()
