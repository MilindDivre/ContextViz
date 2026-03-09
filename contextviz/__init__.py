__version__ = "0.1.0"

from .wrapper import wrap_callable
from .live import LiveContextServer
from .integrations import (
    ContextVizLangChainCallbackHandler,
    instrument_openai_client,
    start_live_dashboard,
)
from .tracker import (
    ContextReport,
    analyze_payload,
    diff_payloads,
    diff_reports,
    render_report,
    report_to_dict,
)

__all__ = [
    "wrap_callable",
    "LiveContextServer",
    "start_live_dashboard",
    "instrument_openai_client",
    "ContextVizLangChainCallbackHandler",
    "ContextReport",
    "analyze_payload",
    "diff_payloads",
    "diff_reports",
    "render_report",
    "report_to_dict",
    "__version__",
]
