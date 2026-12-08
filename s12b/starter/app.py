"""
app.py
------
Streamlit chat UI for QuickLoan — FastFinance's AI loan assistant.

Session 12b: Persistent Conversation Memory — SqliteSaver.

One TODO in this file:

  TODO 1 — Replace MemorySaver with SqliteSaver in _init_session()

This is the only code change between S12 and S12b. Everything else is identical.

Why SqliteSaver?
  - MemorySaver stores checkpoints in RAM: restart Streamlit → all conversations lost.
  - SqliteSaver writes checkpoints to a file on disk: restart Streamlit → all conversations preserved.

How to test:
  1. Start the app: streamlit run app.py
  2. Have a short conversation (ask two questions).
  3. Stop the server (Ctrl+C).
  4. Restart: streamlit run app.py
  5. Copy the previous Session ID from the sidebar and paste it in "Resume thread ID".
  6. Click ▶ Resume — your conversation history reappears.

Run:
    streamlit run app.py   (from inside s12b/starter/)
"""
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
load_dotenv()

from quickloan.agent import build_graph  # noqa: E402
import quickloan.nodes as _nodes        # noqa: E402


# ---------------------------------------------------------------------------
# Token streaming (unchanged from S12)
# ---------------------------------------------------------------------------

class _StreamingState:
    def __init__(self, placeholder, token_delay: float = 0.0) -> None:
        self._placeholder = placeholder
        self._text = ""
        self._delay = token_delay

    def __call__(self, token: str) -> None:
        self._text += token
        self._placeholder.markdown(self._text + "▌")
        if self._delay > 0:
            time.sleep(self._delay)

    @property
    def text(self) -> str:
        return self._text


# ---------------------------------------------------------------------------
# Helper functions (pure, testable — no Streamlit calls)
# ---------------------------------------------------------------------------

def build_input_state(message: str) -> dict:
    return {
        "customer_message":  message,
        "response":          "",
        "specialist":        "",
        "retrieved_docs":    [],
        "compliance_status": "",
    }


def get_thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def compliance_badge(status: str) -> str:
    if status == "PASS":
        return "✅ RBI Compliant"
    if status == "REVISED":
        return "⚠️ Revised"
    if status.startswith("FAIL"):
        return "❌ Violation"
    return ""


def format_route_label(result: dict) -> str:
    qt    = result.get("query_type", "—")
    sp    = result.get("specialist", "—")
    cs    = result.get("compliance_status", "")
    badge = compliance_badge(cs)
    label = f"Route: {qt} → {sp}"
    if badge:
        label += f" | {badge}"
    return label


def is_escalated(result: dict) -> bool:
    return result.get("specialist", "") == "escalated"


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def _init_session() -> None:
    if "graph" not in st.session_state:
        from langgraph.checkpoint.memory import MemorySaver

        # TODO 1: Replace MemorySaver with SqliteSaver
        #
        # Steps:
        #   1. Import sqlite3 and SqliteSaver:
        #        import sqlite3
        #        from langgraph.checkpoint.sqlite import SqliteSaver
        #        from quickloan.config import CHECKPOINT_DB
        #
        #   2. Open a database connection:
        #        conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
        #        st.session_state.conn = conn
        #
        #   3. Build the graph with SqliteSaver:
        #        st.session_state.graph = build_graph(checkpointer=SqliteSaver(conn))
        #
        #   4. Add query-param and env-var resume support (optional stretch):
        #        qp_id     = st.query_params.get("thread_id", "").strip()
        #        resume_id = st.session_state.pop("_resume_thread_id", None)
        #        env_id    = os.getenv("DEMO_THREAD_ID", "").strip()
        #        thread_id = qp_id or resume_id or env_id or str(uuid4())
        #
        # For now, replace just the MemorySaver line below.

        st.session_state.graph     = build_graph(checkpointer=MemorySaver())  # TODO: replace with SqliteSaver
        st.session_state.thread_id = str(uuid4())
        st.session_state.messages  = []
        st.session_state.routes    = []


def _sidebar() -> None:
    with st.sidebar:
        st.header("💰 QuickLoan")
        st.caption("FastFinance AI Loan Assistant")
        st.divider()

        if st.button("🔄 New Conversation", use_container_width=True):
            for key in ["graph", "thread_id", "messages", "routes"]:
                st.session_state.pop(key, None)
            st.rerun()

        if "thread_id" in st.session_state:
            st.caption("Session ID (copy to resume):")
            st.code(st.session_state.thread_id, language=None)

        st.divider()

        resume_input = st.text_input("Resume thread ID:", placeholder="Paste a previous session ID")
        if st.button("▶ Resume", use_container_width=True) and resume_input.strip():
            for key in ["graph", "thread_id", "messages", "routes"]:
                st.session_state.pop(key, None)
            st.session_state["_resume_thread_id"] = resume_input.strip()
            st.rerun()

        st.divider()
        st.subheader("Agents")
        st.markdown(
            "- **Supervisor** — classifies query\n"
            "- **Rates Agent** — live interest rates via MCP\n"
            "- **Policy Agent** — loan policy via RAG\n"
            "- **Compliance Agent** — RBI rules check\n"
            "- **Escalate** → officer / **Decline** → out-of-scope"
        )

        st.divider()
        st.subheader("Demo settings")
        st.session_state["token_delay"] = st.slider(
            "Token delay (ms)",
            min_value=0, max_value=100, value=st.session_state.get("token_delay", 0),
            step=5,
        )


def _render_history() -> None:
    messages = st.session_state.get("messages", [])
    routes   = st.session_state.get("routes",   [])
    assistant_idx = 0
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if assistant_idx < len(routes):
                st.caption(routes[assistant_idx])
            assistant_idx += 1


def main() -> None:
    st.set_page_config(
        page_title="QuickLoan | FastFinance",
        page_icon="💰",
        layout="wide",
    )
    st.title("💰 QuickLoan | FastFinance")
    st.caption("AI-powered loan assistant — Session 12b: Persistent Conversation Memory")

    _init_session()
    _sidebar()
    _render_history()

    prompt = st.chat_input("Ask about loan rates, eligibility, or our policies…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()

        delay_ms = st.session_state.get("token_delay", 0)
        streamer = _StreamingState(placeholder, token_delay=delay_ms / 1000)
        _nodes._stream_callback = streamer
        try:
            result = st.session_state.graph.invoke(
                build_input_state(prompt),
                config=get_thread_config(st.session_state.thread_id),
            )
        finally:
            _nodes._stream_callback = None

        response    = result["response"]
        route_label = format_route_label(result)

        if is_escalated(result):
            placeholder.warning(response)
        else:
            placeholder.markdown(response)
        st.caption(route_label)

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.session_state.routes.append(route_label)


if __name__ == "__main__":
    main()
