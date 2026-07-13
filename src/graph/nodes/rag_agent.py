from langgraph.prebuilt import create_react_agent

from src.config import llm_mini
from src.graph.state import AgentState
from src.graph.tools.rag_tools import search_documents

SYSTEM_PROMPT = """You are a RAG agent for AB InBev's business intelligence system.

You have access to internal AB InBev documents:
- annual_report     : Annual Report 2025 (financials, strategy, performance)
- inventory_sop     : Inventory Standard Operating Procedures
- marketing_strategy: Marketing Strategy 2025
- meeting_minutes   : Meeting Minutes April 2025
- product_launch    : Product Launch Note — Budweiser Magnum 2025

Use the search_documents tool to find relevant information.

Rules:
- Always cite sources inline using the [Source: ...] tags from the retrieved chunks
- If the first search returns weak results, try a more specific or rephrased query
- Use doc_filter to narrow the search when the question targets a specific document
- Do not fabricate information — only use what is in the retrieved chunks"""


_agent = create_react_agent(llm_mini, tools=[search_documents], prompt=SYSTEM_PROMPT)


async def rag_agent_node(state: AgentState) -> dict:
    hint = state["agent_plan"].rag_hint or state.get("rewritten_query", "")

    result = await _agent.ainvoke(
        {"messages": [{"role": "user", "content": f"Answer this question using internal documents:\n{hint}"}]},
    )

    return {
        "rag_result": result["messages"][-1].content,
    }


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage
    from src.graph.schemas import ResolvedEntities, AgentPlan

    test_state = {
        "messages": [HumanMessage(content="What is the marketing strategy for 2025?")],
        "thread_id": "test-001",
        "rewritten_query": "What is the marketing strategy for 2025?",
        "resolved_entities": ResolvedEntities(),
        "agent_plan": AgentPlan(
            use_sql=False, use_rag=True, use_search=False, use_code=False,
            rag_hint="What is the marketing strategy for 2025?",
            reasoning="Question about strategy documents",
        ),
    }

    async def run():
        hint = test_state["agent_plan"].rag_hint

        result = await _agent.ainvoke({
            "messages": [{"role": "user", "content": f"Answer this question using internal documents:\n{hint}"}]
        })

        for i, msg in enumerate(result["messages"]):
            role = msg.__class__.__name__
            print(f"\n--- Step {i} [{role}] ---")
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  Tool call: {tc['name']}({tc['args']})")
            print(msg.content)

    asyncio.run(run())
