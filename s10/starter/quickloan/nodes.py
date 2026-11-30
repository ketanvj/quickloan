"""
quickloan/nodes.py  (starter)
------------------------------
Session 10: Supervisor + Specialist Agents.

Split the single respond() node from S09 into two specialist subgraphs:
  - Policy Agent: retrieve_docs → respond  (RAG, plain llm, no tools)
  - Rates Agent:  respond                  (MCP tool calls, llm_with_tools)

4 TODOs in this file + 1 TODO in agent.py = 5 total for this session:

  TODO 1 — create_policy_agent()      build the Policy subgraph
  TODO 2 — create_rates_agent()       build the Rates subgraph
  TODO 3 — call_policy_agent()        supervisor node: invoke Policy Agent
  TODO 4 — call_rates_agent()         supervisor node: invoke Rates Agent

  (TODO 5 is in agent.py — wire the supervisor graph)

IMPORTANT: TODOs 1 and 2 must be done FIRST.
_policy_agent = create_policy_agent() runs at module import time.
If create_policy_agent() raises NotImplementedError, the entire module
fails to import — which blocks TODOs 3 and 4.

Quick self-test after each milestone:
  # After TODO 1 + 2:
  python -c "
  import sys; sys.path.insert(0, '.')
  from quickloan.nodes import create_policy_agent, create_rates_agent
  print('policy:', create_policy_agent())
  print('rates:', create_rates_agent())"

  # After all 5 TODOs:
  python -m quickloan.agent   # from s10/starter/
"""
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import END, START, StateGraph

from .config import (
    CLASSIFY_SYSTEM,
    DECLINE_RESPONSE,
    EMBED_MODEL,
    ESCALATE_RESPONSE,
    POLICY_SYSTEM_PROMPT,
    RETRIEVAL_K,
    RETRIEVAL_SCORE_THRESHOLD,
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


# ---------------------------------------------------------------------------
# Specialist agent node functions (PROVIDED — read these, do not modify)
# ---------------------------------------------------------------------------

def _policy_retrieve(state: QuickLoanState) -> dict:
    """Policy Agent node 1 of 2: retrieve relevant policy chunks from ChromaDB."""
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
        return {"retrieved_docs": retrieved}
    except Exception as e:
        print(f"[QuickLoan] Policy Agent retrieval error: {e}")
        return {"retrieved_docs": []}


def _policy_respond(state: QuickLoanState) -> dict:
    """Policy Agent node 2 of 2: generate answer using RAG context."""
    history   = state.get("history", [])
    retrieved = state.get("retrieved_docs", [])

    if retrieved:
        context_block  = "\n\n".join(f"<policy_chunk>\n{chunk}\n</policy_chunk>" for chunk in retrieved)
        system_content = (
            POLICY_SYSTEM_PROMPT
            + f"\n\n<retrieved_documents>\n{context_block}\n</retrieved_documents>"
        )
    else:
        system_content = POLICY_SYSTEM_PROMPT

    messages = [SystemMessage(content=system_content)]
    for turn in history:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=state["customer_message"]))

    try:
        result        = llm.invoke(messages)
        response_text = result.content
    except Exception as e:
        print(f"[QuickLoan] Policy Agent LLM error: {e}")
        response_text = "I am temporarily unavailable. Please try again in a moment."

    return {
        "response": response_text,
        "history":  history + [
            {"role": "user",      "content": state["customer_message"]},
            {"role": "assistant", "content": response_text},
        ],
    }


def _rates_respond(state: QuickLoanState) -> dict:
    """Rates Agent node: answer using MCP tool calls for live rate/eligibility data."""
    history  = state.get("history", [])
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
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
                    f"[QuickLoan] Rates Agent MCP: {tc['name']}({tc['args']}) "
                    f"-> {str(tool_output)[:80]}"
                )
                messages.append(ToolMessage(content=str(tool_output), tool_call_id=tc["id"]))
            tool_rounds += 1
            result = llm_with_tools.invoke(messages)

        response_text = result.content or "I am temporarily unavailable. Please try again in a moment."

    except Exception as e:
        print(f"[QuickLoan] Rates Agent LLM error: {e}")
        response_text = "I am temporarily unavailable. Please try again in a moment."

    return {
        "response": response_text,
        "history":  history + [
            {"role": "user",      "content": state["customer_message"]},
            {"role": "assistant", "content": response_text},
        ],
    }


# ---------------------------------------------------------------------------
# TODO 1 of 4 — implement create_policy_agent()
# ---------------------------------------------------------------------------
# Build the Policy Agent as a compiled subgraph.
# Two nodes: retrieve_docs → respond → END.
#
# Shape:
#   builder = StateGraph(QuickLoanState)
#   builder.add_node("retrieve_docs", _policy_retrieve)
#   builder.add_node("respond",       _policy_respond)
#   builder.add_edge(START, "retrieve_docs")
#   builder.add_edge("retrieve_docs", "respond")
#   builder.add_edge("respond",       END)
#   return builder.compile()
# ---------------------------------------------------------------------------

def create_policy_agent():
    """Return a compiled Policy Agent subgraph (retrieve_docs → respond → END)."""
    # TODO 1: build StateGraph, add retrieve_docs + respond nodes, compile()
    raise NotImplementedError("TODO 1: implement create_policy_agent()")


# ---------------------------------------------------------------------------
# TODO 2 of 4 — implement create_rates_agent()
# ---------------------------------------------------------------------------
# Build the Rates Agent as a compiled subgraph.
# One node: respond → END.
#
# Shape:
#   builder = StateGraph(QuickLoanState)
#   builder.add_node("respond", _rates_respond)
#   builder.add_edge(START, "respond")
#   builder.add_edge("respond", END)
#   return builder.compile()
# ---------------------------------------------------------------------------

def create_rates_agent():
    """Return a compiled Rates Agent subgraph (respond → END)."""
    # TODO 2: build StateGraph, add respond node, compile()
    raise NotImplementedError("TODO 2: implement create_rates_agent()")


# Module-level instances — built once at import time, reused for every query.
_policy_agent = create_policy_agent()
_rates_agent  = create_rates_agent()


# ---------------------------------------------------------------------------
# Supervisor nodes (provided)
# ---------------------------------------------------------------------------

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
        if "POLICY" in raw:
            query_type = "POLICY"
        elif "COMPLEX" in raw:
            query_type = "COMPLEX"
        elif "OUT_OF_SCOPE" in raw or "OUT OF SCOPE" in raw:
            query_type = "OUT_OF_SCOPE"
        elif "RATES" in raw:
            query_type = "RATES"
        else:
            print(f"[QuickLoan] Unexpected classifier output: {repr(raw)} — defaulting to RATES")
            query_type = "RATES"
    except Exception as e:
        print(f"[QuickLoan] Supervisor classification error: {e}")
        query_type = "RATES"
    return {"query_type": query_type}


def route_supervisor(state: QuickLoanState) -> str:
    qt = state.get("query_type", "RATES")
    if qt == "POLICY":
        return "call_policy_agent"
    if qt == "COMPLEX":
        return "escalate"
    if qt == "OUT_OF_SCOPE":
        return "decline"
    return "call_rates_agent"


# ---------------------------------------------------------------------------
# TODO 3 of 4 — implement call_policy_agent()
# ---------------------------------------------------------------------------
# Supervisor node: invoke the Policy Agent subgraph and return its output.
#
# Shape:
#   print("[QuickLoan] Supervisor → Policy Agent")
#   result = _policy_agent.invoke({
#       "customer_message": state["customer_message"],
#       "history":          state.get("history", []),
#       "response":         "",
#       "query_type":       state.get("query_type", "POLICY"),
#       "retrieved_docs":   [],
#       "specialist":       "",
#   })
#   return {
#       "response":       result["response"],
#       "retrieved_docs": result.get("retrieved_docs", []),
#       "history":        result.get("history", state.get("history", [])),
#       "specialist":     "policy_agent",
#   }
# ---------------------------------------------------------------------------

def call_policy_agent(state: QuickLoanState) -> dict:
    """Supervisor node: delegate POLICY query to Policy Agent subgraph."""
    # TODO 3: invoke _policy_agent with a fresh dict, return response + specialist
    raise NotImplementedError("TODO 3: implement call_policy_agent()")


# ---------------------------------------------------------------------------
# TODO 4 of 4 — implement call_rates_agent()
# ---------------------------------------------------------------------------
# Same pattern as TODO 3, but for the Rates Agent.
#
# Shape:
#   print("[QuickLoan] Supervisor → Rates Agent")
#   result = _rates_agent.invoke({
#       "customer_message": state["customer_message"],
#       "history":          state.get("history", []),
#       "response":         "",
#       "query_type":       state.get("query_type", "RATES"),
#       "retrieved_docs":   [],
#       "specialist":       "",
#   })
#   return {
#       "response":   result["response"],
#       "history":    result.get("history", state.get("history", [])),
#       "specialist": "rates_agent",
#   }
# ---------------------------------------------------------------------------

def call_rates_agent(state: QuickLoanState) -> dict:
    """Supervisor node: delegate RATES query to Rates Agent subgraph."""
    # TODO 4: invoke _rates_agent with a fresh dict, return response + specialist
    raise NotImplementedError("TODO 4: implement call_rates_agent()")


def escalate(state: QuickLoanState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": ESCALATE_RESPONSE},
    ]
    return {"response": ESCALATE_RESPONSE, "history": new_history, "specialist": "escalated"}


def decline(state: QuickLoanState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": DECLINE_RESPONSE},
    ]
    return {"response": DECLINE_RESPONSE, "history": new_history, "specialist": "declined"}
