import asyncio
import base64
from uuid import uuid4

import streamlit as st
from langchain_core.messages import HumanMessage

from src.graph.graph import app

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AB InBev BI Assistant",
    page_icon="🍺",
    layout="wide",
)

st.title("🍺 AB InBev Business Intelligence Assistant")
st.caption("Ask questions about sales, inventory, campaigns, products, and internal documents.")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role", "content", "trace"}


# ---------------------------------------------------------------------------
# Helper: render answer + optional chart
# ---------------------------------------------------------------------------
def _render_answer(content: str, code_result: str = ""):
    st.markdown(content)
    if code_result and code_result.startswith("IMAGE_B64:"):
        b64_part = code_result.split("IMAGE_B64:", 1)[1].strip()
        try:
            st.image(base64.b64decode(b64_part), use_container_width=True)
        except Exception:
            st.warning("Chart could not be rendered.")


# ---------------------------------------------------------------------------
# Helper: expandable agent trace
# ---------------------------------------------------------------------------
def _render_trace(trace: dict):
    plan = trace.get("agent_plan", {})
    has_agents = any(plan.get(k) for k in ("use_sql", "use_rag", "use_search", "use_code"))
    has_results = any(trace.get(k) for k in ("sql_answer", "rag_result", "search_result"))
    if not has_agents and not has_results:
        return

    with st.expander("🔍 Agent Trace", expanded=False):
        if has_agents:
            agents = []
            if plan.get("use_sql"):    agents.append("sql_agent")
            if plan.get("use_rag"):    agents.append("rag_agent")
            if plan.get("use_search"): agents.append("search_agent")
            if plan.get("use_code"):   agents.append("code_agent")
            st.markdown(f"**Agents invoked:** {', '.join(agents)}")
            if plan.get("reasoning"):
                st.caption(f"Reasoning: {plan['reasoning']}")

        if trace.get("sql_answer"):
            st.markdown("**SQL Result:**")
            st.code(trace["sql_answer"], language="markdown")

        if trace.get("rag_result"):
            st.markdown("**RAG Result:**")
            st.code(trace["rag_result"], language="markdown")

        if trace.get("search_result"):
            st.markdown("**Search Result:**")
            st.code(trace["search_result"], language="markdown")

        if trace.get("retry_count", 0) > 0:
            st.markdown(f"**Validation retries:** {trace['retry_count']}")

        if trace.get("validation_issues"):
            st.warning(f"Validation issues: {trace['validation_issues']}")


# ---------------------------------------------------------------------------
# Render existing chat history on rerun
# ---------------------------------------------------------------------------
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            _render_answer(msg["content"], msg.get("code_result", ""))
            if msg.get("trace"):
                _render_trace(msg["trace"])
        else:
            st.markdown(msg["content"])


# ---------------------------------------------------------------------------
# Streaming graph execution
# ---------------------------------------------------------------------------
async def stream_response(query: str):
    """Yield (event_type, data) from the graph stream."""
    config = {"configurable": {"thread_id": st.session_state.thread_id}, "recursion_limit": 100}
    input_state = {
        "messages": [HumanMessage(content=query)],
        "thread_id": st.session_state.thread_id,
        "retry_count": 0,
        "validation_issues": "",
    }

    _NODE_LABELS = {
        "preprocessor":  "Understanding your question...",
        "orchestrator":  "Planning which agents to use...",
        "sql_agent":     "Querying the database...",
        "rag_agent":     "Searching internal documents...",
        "search_agent":  "Searching the web...",
        "code_agent":    "Running data analysis...",
        "synthesizer":   "Generating answer...",
        "validator":     "Verifying answer quality...",
    }
    _TRACKED_NODES = set(_NODE_LABELS)

    async for event in app.astream_events(input_state, config=config, version="v2"):
        kind = event["event"]
        name = event.get("name", "")

        if kind == "on_chain_start" and name in _TRACKED_NODES:
            yield ("status", _NODE_LABELS[name])

        elif kind == "on_chat_model_stream":
            # Only stream tokens from the synthesizer node
            tags = event.get("tags", [])
            if any("synthesizer" in str(t) for t in tags):
                chunk = event["data"].get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    yield ("token", chunk.content)

        elif kind == "on_chain_end" and name == "LangGraph":
            yield ("done", event["data"].get("output", {}))


# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask a business question..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        status_box    = st.empty()
        answer_box    = st.empty()
        streamed_text = []
        result_holder = {"final_state": {}}

        async def _run():
            async for etype, data in stream_response(prompt):
                if etype == "status":
                    status_box.status(data, state="running")
                elif etype == "token":
                    streamed_text.append(data)
                    answer_box.markdown("".join(streamed_text) + "▌")
                elif etype == "done":
                    result_holder["final_state"] = data

        asyncio.run(_run())
        final_state = result_holder["final_state"]

        status_box.empty()
        answer_box.empty()

        # Prefer state final_answer (handles non-streaming paths like greetings / fallback)
        final_answer = final_state.get("final_answer") or "".join(streamed_text)
        if not final_answer:
            final_answer = "I was unable to generate an answer. Please try rephrasing your question."

        code_result = final_state.get("code_result", "")
        _render_answer(final_answer, code_result)

        # Build trace from agent_plan flags
        raw_plan = final_state.get("agent_plan")
        plan_dict = {}
        if raw_plan:
            plan_dict = {
                "use_sql":    getattr(raw_plan, "use_sql", False),
                "use_rag":    getattr(raw_plan, "use_rag", False),
                "use_search": getattr(raw_plan, "use_search", False),
                "use_code":   getattr(raw_plan, "use_code", False),
                "reasoning":  getattr(raw_plan, "reasoning", ""),
            }

        trace = {
            "agent_plan":        plan_dict,
            "sql_answer":        final_state.get("sql_agent_answer", ""),
            "rag_result":        final_state.get("rag_result", ""),
            "search_result":     final_state.get("search_result", ""),
            "retry_count":       final_state.get("retry_count", 0),
            "validation_issues": final_state.get("validation_issues", ""),
        }
        _render_trace(trace)

    st.session_state.chat_history.append({
        "role":        "assistant",
        "content":     final_answer,
        "code_result": code_result,
        "trace":       trace,
    })
