from __future__ import annotations

from typing import Any, Dict, List, Optional

from .live import LiveContextServer
from .tracker import analyze_payload
from .wrapper import _extract_response_usage, wrap_callable

try:
    from langchain_core.callbacks import BaseCallbackHandler  # type: ignore
except Exception:  # pragma: no cover
    class BaseCallbackHandler:  # type: ignore
        pass


def start_live_dashboard(
    port: int = 8765,
    host: str = "127.0.0.1",
    max_history: int = 200,
    auto_start: bool = True,
) -> LiveContextServer:
    return LiveContextServer(
        host=host,
        port=port,
        max_history=max_history,
        auto_start=auto_start,
    )


def instrument_openai_client(
    client: Any,
    *,
    context_window: Optional[int] = None,
    model: Optional[str] = None,
    live_server: Optional[LiveContextServer] = None,
    live_label: Optional[str] = None,
    bar_width: int = 40,
    show_sections: bool = True,
    color: Optional[bool] = None,
    output=None,
) -> Any:
    """Wrap common OpenAI SDK create methods in-place and return the same client."""

    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        chat_create = getattr(client.chat.completions, "create", None)
        if callable(chat_create):
            client.chat.completions.create = wrap_callable(
                chat_create,
                context_window=context_window,
                model=model,
                bar_width=bar_width,
                show_sections=show_sections,
                color=color,
                output=output,
                live_server=live_server,
                live_label=live_label,
            )

    if hasattr(client, "responses"):
        responses_create = getattr(client.responses, "create", None)
        if callable(responses_create):
            client.responses.create = wrap_callable(
                responses_create,
                context_window=context_window,
                model=model,
                bar_width=bar_width,
                show_sections=show_sections,
                color=color,
                output=output,
                live_server=live_server,
                live_label=live_label,
            )
    return client


def _role_from_msg(msg: Any) -> str:
    role = getattr(msg, "type", None) or getattr(msg, "role", None)
    if isinstance(role, str):
        return "assistant" if role == "ai" else role
    return "user"


def _content_from_msg(msg: Any) -> Any:
    content = getattr(msg, "content", None)
    if content is not None:
        return content
    if isinstance(msg, dict):
        return msg.get("content")
    return str(msg)


def _to_openai_messages(messages: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for msg in messages:
        out.append({"role": _role_from_msg(msg), "content": _content_from_msg(msg)})
    return out


def _extract_langchain_usage(response: Any) -> Dict[str, Optional[int]]:
    llm_output = getattr(response, "llm_output", None)
    if llm_output is None and isinstance(response, dict):
        llm_output = response.get("llm_output")

    if isinstance(llm_output, dict):
        token_usage = llm_output.get("token_usage") or llm_output.get("usage")
        if isinstance(token_usage, dict):
            usage_dict = {"usage": token_usage}
            return _extract_response_usage(usage_dict)
    return {"input_tokens": None, "output_tokens": None, "total_tokens": None}


class ContextVizLangChainCallbackHandler(BaseCallbackHandler):
    """Callback handler for LangChain/LangGraph model calls."""

    def __init__(
        self,
        *,
        live_server: LiveContextServer,
        context_window: Optional[int] = None,
        model: Optional[str] = None,
        label: str = "langgraph-agent",
    ) -> None:
        self.live_server = live_server
        self.context_window = context_window
        self.model = model
        self.label = label
        self._pending_reports: Dict[str, Any] = {}

    def _run_key(self, run_id: Any, fallback: str = "default") -> str:
        return str(run_id) if run_id is not None else fallback

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[Any]],
        *,
        run_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        self.live_server.start()
        invocation = kwargs.get("invocation_params") or {}
        chosen_model = self.model or invocation.get("model")
        first_batch = messages[0] if messages else []
        payload: Dict[str, Any] = {
            "messages": _to_openai_messages(first_batch),
        }
        if chosen_model:
            payload["model"] = chosen_model
        if self.context_window:
            payload["context_window"] = self.context_window

        report = analyze_payload(payload, model=chosen_model)
        key = self._run_key(run_id, fallback=str(id(first_batch)))
        self._pending_reports[key] = report
        self.live_server.publish(report, label=self.label, stage="prompt_estimate")
        return None

    def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> Any:
        key = self._run_key(run_id)
        report = self._pending_reports.pop(key, None)
        if report is None:
            return None
        usage = _extract_langchain_usage(response)
        self.live_server.publish(
            report,
            label=self.label,
            stage="after_response",
            response_usage=usage,
        )
        return None
