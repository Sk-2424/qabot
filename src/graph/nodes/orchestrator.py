from src.config import llm_main
from src.graph.schemas import AgentPlan
from src.graph.state import AgentState


SYSTEM_PROMPT = """You are the orchestrator for an AB InBev business intelligence assistant.

Your job is to decide which sub-agents are needed to answer the query and provide each with a focused hint.

Available agents:
- SQL agent      → queries SQLite tables: sales, product_master, inventory, marketing_campaign, distributor_master
- RAG agent      → searches internal documents: annual report, inventory SOP, marketing strategy, meeting minutes, product launch note
- Search agent   → searches the internet for external or real-time information
- Code agent     → runs Python on top of SQL/RAG results to produce charts or metric calculations

## Routing rules — follow exactly

### SQL agent (use_sql=True)
Use for any question that needs numbers or structured records from the database:
sales figures, revenue, units sold, discounts, inventory stock levels, campaign budgets, distributor rankings, product data.
The database has NO information about strategy documents, external trends, or market news.

### RAG agent (use_rag=True)
Use for questions about internal company documents ONLY:
- "annual report", "marketing strategy", "meeting minutes", "inventory SOP", "product launch note"
- Questions that ask what a document says, summarizes, or contains
DO NOT use for external trends, news, competitor data, or market information.

### Search agent (use_search=True)
Use ONLY for external or real-time information that is NOT in the database or internal documents:
- Market trends, industry news, competitor analysis, regulatory updates
- Any question containing: "trend", "market trend", "industry", "competitor", "news", "benchmark", "latest", "regulatory"
If the question is about external/market information → use_search=True, use_sql=False, use_rag=False.

### Code agent (use_code=True)
Use ONLY when the user explicitly asks for:
- A chart, plot, graph, bar chart, pie chart, line chart, or visualization
- A pivot table, ranking table, or growth rate calculation
DO NOT use code for general number questions — SQL handles those directly.
REQUIRED: use_code=True is only valid when use_sql=True or use_rag=True is also True.

## Decision examples

| Query | use_sql | use_rag | use_search | use_code |
|-------|---------|---------|------------|----------|
| Top 5 products by revenue | True | False | False | False |
| What is the marketing strategy for 2025? | False | True | False | False |
| Beer market trends in India | False | False | True | False |
| Show a bar chart of revenue by brand | True | False | False | True |
| What did the annual report say about growth? | False | True | False | False |
| Compare our sales vs industry benchmark | True | False | True | False |
| Which distributor had the highest discount? | True | False | False | False |
| Plot inventory stock by warehouse | True | False | False | True |

If retrying due to validation failure, adjust the plan based on the validation_issues provided.

Be precise in your hints — the sub-agents use them as their primary search/query direction."""


async def orchestrator_node(state: AgentState) -> dict:
    llm = llm_main.with_structured_output(AgentPlan)

    validation_context = ""
    if state.get("validation_issues"):
        validation_context = f"\n\nPrevious attempt failed validation. Issues:\n{state['validation_issues']}\nAdjust your plan to address these issues."

    user_prompt = f"""Query: {state["rewritten_query"]}

Entities: {state["resolved_entities"]}
{validation_context}

Decide which agents to invoke and provide focused hints for each."""

    plan: AgentPlan = await llm.ainvoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ])

    return {"agent_plan": plan}


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage
    from src.graph.schemas import ResolvedEntities

    test_state = {
        "messages": [HumanMessage(content="What were total Budweiser sales in Q1 2025 by region? Plot a bar chart.")],
        "thread_id": "test-001",
        "rewritten_query": "What were total Budweiser sales in Q1 2025 by region? Plot a bar chart.",
        "resolved_entities": ResolvedEntities(products=["Budweiser"], date_range="Q1 2025", metrics=["sales"]),
        "validation_issues": "",
    }

    result = asyncio.run(orchestrator_node(test_state))
    print(result)
