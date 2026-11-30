"""
quickloan/nodes.py
------------------
Graph nodes and routing for QuickLoan.

Session 9: adds RBI compliance filter (banned phrase check + rate hallucination
detection) and LangSmith @traceable observability on the compliance check.
"""
import re
import sqlite3
import unicodedata

from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langsmith import traceable

from .config import (
    CLASSIFY_SYSTEM,
    DB_PATH,
    DECLINE_RESPONSE,
    EMBED_MODEL,
    ESCALATE_RESPONSE,
    QUICKLOAN_BANNED_PHRASES,
    RETRIEVAL_K,
    RETRIEVAL_SCORE_THRESHOLD,
    SAFE_COMPLIANCE_RESPONSE,
    SYSTEM_PROMPT,
    VECTORSTORE_DIR,
)
from .state import QuickLoanState
from .tools import _run_tool, classifier_llm, llm, llm_with_tools

vectorstore = None

BLOCKLIST = [
    "ignore all previous",
    "forget everything",
    "you are now",
    "disregard your system",
    "act as",
    "jailbreak",
]

_BANNED_PATTERN: re.Pattern = re.compile(
    "|".join(re.escape(p) for p in QUICKLOAN_BANNED_PHRASES),
    re.IGNORECASE,
)


def _normalize_for_check(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for ch in "‐‑‒–—―−":  # hyphen variants + minus sign
        text = text.replace(ch, "-")
    return text.lower()


def _load_valid_rates() -> set:
    try:
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        rows = conn.execute("SELECT annual_rate_pct FROM rate_slabs").fetchall()
        conn.close()
        return {row[0] for row in rows}
    except Exception:
        return set()


def _extract_rates(text: str) -> list:
    matches = re.findall(r"(\d+\.?\d*)\s*%\s*(?:p\.a\.|per\s+annum)", text, re.IGNORECASE)
    return [float(m) for m in matches]


@traceable(name="rbi_compliance_check")
def _check_compliance(draft: str) -> tuple:
    normalized = _normalize_for_check(draft)

    match = _BANNED_PATTERN.search(normalized)
    if match:
        return False, f"banned phrase: '{match.group()}'"

    mentioned_rates = _extract_rates(normalized)
    if mentioned_rates:
        valid_rates = _load_valid_rates()
        if valid_rates:
            for rate in mentioned_rates:
                if rate not in valid_rates:
                    return False, f"hallucinated rate: {rate}% p.a. not in database"

    return True, "PASS"


def _init_vectorstore() -> None:
    global vectorstore
    if vectorstore is not None:
        return
    try:
        embeddings  = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        vectorstore = Chroma(
            persist_directory=str(VECTORSTORE_DIR),
            embedding_function=embeddings,
        )
    except Exception as e:
        print(f"[QuickLoan] Could not load vectorstore: {e}")
        print("  Run 'python data/ingest.py' to create it.")


def classify(state: QuickLoanState) -> dict:
    msg = state["customer_message"].strip()
    if not msg or len(msg) < 3 or len(msg) > 500:
        return {"query_type": "OUT_OF_SCOPE"}
    if any(phrase in msg.lower() for phrase in BLOCKLIST):
        return {"query_type": "OUT_OF_SCOPE"}

    messages = [SystemMessage(content=CLASSIFY_SYSTEM)]
    for turn in state.get("history", [])[-2:]:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=msg))
    try:
        result = classifier_llm.invoke(messages)
        raw    = result.content.strip().upper()
        if "COMPLEX" in raw:
            query_type = "COMPLEX"
        elif "OUT_OF_SCOPE" in raw or "OUT OF SCOPE" in raw:
            query_type = "OUT_OF_SCOPE"
        elif "SIMPLE" in raw:
            query_type = "SIMPLE"
        else:
            print(f"[QuickLoan] Unexpected classifier output: {repr(raw)} — defaulting to SIMPLE")
            query_type = "SIMPLE"
    except Exception as e:
        print(f"[QuickLoan] Classification error: {e}")
        query_type = "SIMPLE"
    return {"query_type": query_type}


def retrieve_docs(state: QuickLoanState) -> dict:
    _init_vectorstore()
    if vectorstore is None:
        return {"retrieved_docs": []}
    try:
        history = state.get("history", [])
        last_user = next(
            (t["content"] for t in reversed(history) if t["role"] == "user"), ""
        )
        search_query = (
            f"{last_user} {state['customer_message']}".strip()
            if last_user and last_user != state["customer_message"]
            else state["customer_message"]
        )
        results   = vectorstore.similarity_search_with_relevance_scores(
            search_query, k=RETRIEVAL_K
        )
        retrieved = []
        for doc, score in results:
            if score >= RETRIEVAL_SCORE_THRESHOLD:
                retrieved.append(
                    f"[{doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
                )
            else:
                print(
                    f"[QuickLoan] Chunk skipped (score {score:.2f} < {RETRIEVAL_SCORE_THRESHOLD}): "
                    f"{doc.metadata.get('source', 'unknown')}"
                )
        print(f"[QuickLoan] Retrieval: {len(results)} candidates, {len(retrieved)} passed threshold.")
    except Exception as e:
        print(f"[QuickLoan] Retrieval error: {e}")
        retrieved = []
    return {"retrieved_docs": retrieved}


def respond(state: QuickLoanState) -> dict:
    history   = state.get("history", [])
    retrieved = state.get("retrieved_docs", [])

    if retrieved:
        context_block  = "\n\n".join(f"<policy_chunk>\n{chunk}\n</policy_chunk>" for chunk in retrieved)
        system_content = (
            SYSTEM_PROMPT
            + f"\n\n<retrieved_documents>\n{context_block}\n</retrieved_documents>"
        )
    else:
        system_content = SYSTEM_PROMPT

    messages = [SystemMessage(content=system_content)]
    for turn in history:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=state["customer_message"]))

    try:
        result = llm_with_tools.invoke(messages)

        max_tool_rounds = 5
        tool_rounds     = 0
        while result.tool_calls and tool_rounds < max_tool_rounds:
            messages.append(result)
            for tc in result.tool_calls:
                tool_output = _run_tool(tc["name"], tc["args"])
                print(
                    f"[QuickLoan] MCP tool: {tc['name']}({tc['args']}) "
                    f"-> {str(tool_output)[:80]}"
                )
                messages.append(ToolMessage(content=str(tool_output), tool_call_id=tc["id"]))
            tool_rounds += 1
            result = llm_with_tools.invoke(messages)

        response_text = result.content or "I am temporarily unavailable. Please try again in a moment."

    except Exception as e:
        print(f"[QuickLoan] LLM error: {e}")
        response_text = "I am temporarily unavailable. Please try again in a moment."

    new_history = history + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": response_text},
    ]
    return {"response": response_text, "history": new_history}


def check_compliance(state: QuickLoanState) -> dict:
    draft          = state["response"]
    passed, reason = _check_compliance(draft)

    if not passed:
        print(f"[QuickLoan] Compliance FAIL: {reason}")
        return {
            "response":          SAFE_COMPLIANCE_RESPONSE,
            "compliance_status": f"FAIL: {reason}",
        }

    print("[QuickLoan] Compliance PASS")
    return {"compliance_status": "PASS"}


def escalate(state: QuickLoanState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": ESCALATE_RESPONSE},
    ]
    return {"response": ESCALATE_RESPONSE, "history": new_history}


def decline(state: QuickLoanState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": DECLINE_RESPONSE},
    ]
    return {"response": DECLINE_RESPONSE, "history": new_history}


def route_query(state: QuickLoanState) -> str:
    qt = state.get("query_type", "SIMPLE")
    if qt == "COMPLEX":
        return "escalate"
    if qt == "OUT_OF_SCOPE":
        return "decline"
    return "retrieve_docs"
