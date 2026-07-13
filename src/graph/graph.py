from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langgraph.checkpoint.memory import MemorySaver

from src.graph.state import AgentState
from src.graph.nodes.preprocess import preprocessor_node
from src.graph.nodes.orchestrator import orchestrator_node
from src.graph.nodes.sql_agent import sql_agent_node
from src.graph.nodes.rag_agent import rag_agent_node
from src.graph.nodes.search_agent import search_agent_node
from src.graph.nodes.code_agent import code_agent_node
from src.graph.nodes.synthesizer import synthesizer_node
from src.graph.nodes.validator import validator_node, graceful_fallback_node


def route_after_preprocess(state: AgentState) -> str:
    """Skip to END for non-valid intents (preprocessor already set final_answer); else plan."""
    intent = state.get("intent_type", "valid")
    if intent in ("greeting", "out_of_scope", "needs_clarification"):
        return END
    return "orchestrator"


def fan_out_phase1(state: AgentState) -> list:
    """Fan out to sql/rag/search in parallel based on orchestrator plan (Send API).

    Falls back to synthesizer directly if no agents are flagged.
    """
    plan = state["agent_plan"]
    sends = []
    if plan.use_sql:
        sends.append(Send("sql_agent", state))
    if plan.use_rag:
        sends.append(Send("rag_agent", state))
    if plan.use_search:
        sends.append(Send("search_agent", state))
    if not sends:
        sends.append(Send("synthesizer", state))
    return sends


def route_phase2(state: AgentState) -> str:
    """After phase1 converges: run code_agent only if flagged AND data exists."""
    plan = state.get("agent_plan")
    if not plan or not plan.use_code:
        return "synthesizer"
    has_data = bool(state.get("sql_agent_output")) or bool(state.get("rag_result"))
    if not has_data:
        return "synthesizer"
    return "code_agent"


def route_after_validation(state: AgentState) -> str:
    """Retry loop: pass → END, fail + retries left → orchestrator, exhausted → fallback."""
    if state.get("validation_passed"):
        return END
    retry_count = state.get("retry_count", 0)
    if retry_count < 2:
        return "orchestrator"
    return "graceful_fallback"


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # --- nodes ---
    graph.add_node("preprocessor",      preprocessor_node)
    graph.add_node("orchestrator",      orchestrator_node)
    graph.add_node("sql_agent",         sql_agent_node)
    graph.add_node("rag_agent",         rag_agent_node)
    graph.add_node("search_agent",      search_agent_node)
    graph.add_node("phase2_router",     lambda _: {})   # convergence point; routing happens in conditional edge
    graph.add_node("code_agent",        code_agent_node)
    graph.add_node("synthesizer",       synthesizer_node)
    graph.add_node("validator",         validator_node)
    graph.add_node("graceful_fallback", graceful_fallback_node)

    # --- entry ---
    graph.add_edge(START, "preprocessor")

    # --- preprocessor → END or orchestrator ---
    graph.add_conditional_edges(
        "preprocessor",
        route_after_preprocess,
        {END: END, "orchestrator": "orchestrator"},
    )

    # --- orchestrator → phase1 fan-out (parallel Send) ---
    graph.add_conditional_edges(
        "orchestrator",
        fan_out_phase1,
        ["sql_agent", "rag_agent", "search_agent", "synthesizer"],
    )

    # --- phase1 agents converge at phase2_router ---
    graph.add_edge("sql_agent",    "phase2_router")
    graph.add_edge("rag_agent",    "phase2_router")
    graph.add_edge("search_agent", "phase2_router")

    # --- phase2_router → code_agent or synthesizer ---
    graph.add_conditional_edges(
        "phase2_router",
        route_phase2,
        {"code_agent": "code_agent", "synthesizer": "synthesizer"},
    )

    # --- code_agent → synthesizer ---
    graph.add_edge("code_agent", "synthesizer")

    # --- synthesizer → validator ---
    graph.add_edge("synthesizer", "validator")

    # --- validator → END / retry / fallback ---
    graph.add_conditional_edges(
        "validator",
        route_after_validation,
        {END: END, "orchestrator": "orchestrator", "graceful_fallback": "graceful_fallback"},
    )
    graph.add_edge("graceful_fallback", END)

    return graph.compile(checkpointer=MemorySaver())


# Singleton compiled graph — imported by app.py
app = build_graph()


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage

    async def run(query: str, thread_id: str = "test-001"):
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
        result = await app.ainvoke(
            {"messages": [HumanMessage(content=query)], "thread_id": thread_id},
            config=config,
        )
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        plan = result.get("agent_plan")
        if plan:
            print(f"Plan: sql={plan.use_sql}, rag={plan.use_rag}, search={plan.use_search}, code={plan.use_code}")
        print(f"{'='*60}")
        print(result.get("final_answer", "(no final_answer in state)"))

    asyncio.run(run("Hello! What can you help me with?"))
