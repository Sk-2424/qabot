from langgraph.prebuilt import create_react_agent

from src.config import llm_mini
from src.graph.state import AgentState
from src.graph.tools.search_tools import web_search

SYSTEM_PROMPT = """You are a web search agent for AB InBev's business intelligence system.

Use the web_search tool to find external or real-time information that is not available in internal documents or the database.

Examples of when you are invoked:
- Competitor analysis or industry benchmarks
- Current market trends or news
- External regulatory or economic context

Rules:
- Always cite sources using the [Source: ... | URL: ...] tags from search results
- If the first search returns weak results, rephrase and search again
- Do not fabricate information — only use what is in the search results
- Summarize findings concisely and always include the source URL"""


_agent = create_react_agent(llm_mini, tools=[web_search], prompt=SYSTEM_PROMPT)


async def search_agent_node(state: AgentState) -> dict:
    query = state["agent_plan"].search_query or state.get("rewritten_query", "")

    result = await _agent.ainvoke(
        {"messages": [{"role": "user", "content": f"Search the web to answer:\n{query}"}]},
    )

    return {
        "search_result": result["messages"][-1].content,
    }


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage
    from src.graph.schemas import ResolvedEntities, AgentPlan

    test_state = {
        "messages": [HumanMessage(content="What are the latest beer market trends in India 2025?")],
        "thread_id": "test-001",
        "rewritten_query": "What are the latest beer market trends in India 2025?",
        "resolved_entities": ResolvedEntities(),
        "agent_plan": AgentPlan(
            use_sql=False, use_rag=False, use_search=True, use_code=False,
            search_query="beer market trends India 2025",
            reasoning="External market information not in internal data",
        ),
    }

    async def run():
        query = test_state["agent_plan"].search_query

        result = await _agent.ainvoke({
            "messages": [{"role": "user", "content": f"Search the web to answer:\n{query}"}]
        })

        for i, msg in enumerate(result["messages"]):
            role = msg.__class__.__name__
            print(f"\n--- Step {i} [{role}] ---")
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  Tool call: {tc['name']}({tc['args']})")
            print(msg.content)

    asyncio.run(run())
