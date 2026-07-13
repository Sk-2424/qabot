from langgraph.prebuilt import create_react_agent

from src.config import llm_mini
from src.graph.state import AgentState
from src.graph.tools.sql_tools import run_sql_query, validate_sql_query

DB_SCHEMA = """
Table: sales
  - sale_id        : unique identifier for each sale record
  - sale_date      : date the sale occurred (TEXT, format YYYY-MM-DD)
  - product_id     : foreign key to product_master
  - distributor_id : foreign key to distributor_master
  - campaign_id    : foreign key to marketing_campaign (nullable — not all sales are tied to a campaign)
  - region         : sales region where the sale happened (e.g. North, South, East, West)
  - city           : city where the sale happened
  - units_sold     : number of product units sold in this transaction
  - revenue        : total revenue in INR for this transaction
  - discount_pct   : discount applied as a percentage 0–100 (e.g. 15 means 15% off, 0 means no discount)

Table: product_master
  - product_id     : unique identifier for each product
  - product_name   : full product name (e.g. Budweiser, Corona, Stella Artois, Hoegaarden)
  - brand          : brand family the product belongs to
  - category       : product category (e.g. Lager, Stout, Wheat Beer)
  - price          : standard unit selling price in INR
  - launch_date    : date the product was launched (TEXT, format YYYY-MM-DD)
  - is_active      : 1 if the product is currently active/sold, 0 if discontinued

Table: inventory
  - inventory_id      : unique identifier for each inventory record
  - product_id        : foreign key to product_master
  - warehouse         : name or location of the warehouse
  - stock_units       : current number of units in stock at this warehouse
  - reorder_level     : minimum stock threshold — if stock_units falls below this, a reorder is needed
  - last_restock_date : date inventory was last replenished (TEXT, format YYYY-MM-DD)

Table: marketing_campaign
  - campaign_id    : unique identifier for each campaign
  - campaign_name  : descriptive name of the campaign
  - product_id     : product this campaign is promoting (foreign key to product_master)
  - start_date     : campaign start date (TEXT, format YYYY-MM-DD)
  - end_date       : campaign end date (TEXT, format YYYY-MM-DD)
  - budget         : total campaign spend budget in INR
  - channel        : marketing channel used (e.g. Digital, TV, OOH, Print, Social Media)
  - target_region  : region this campaign is targeting

Table: distributor_master
  - distributor_id   : unique identifier for each distributor
  - distributor_name : full name of the distributor company
  - region           : region the distributor operates in
  - city             : city where the distributor is based
  - tier             : distributor tier/classification (1 = premium partner, 2 = standard, 3 = basic)
  - contact_email    : primary contact email for the distributor

Notes:
  - All dates are stored as TEXT in ISO format YYYY-MM-DD
  - revenue and budget are in INR (Indian Rupees)
  - Use strftime('%Y-%m', date_col) for monthly grouping
  - Use strftime('%Y', date_col) for yearly grouping
  - Quarter mapping: Q1=01–03, Q2=04–06, Q3=07–09, Q4=10–12
  - Join sales → product_master ON sales.product_id = product_master.product_id
  - Join sales → distributor_master ON sales.distributor_id = distributor_master.distributor_id
  - Join sales → marketing_campaign ON sales.campaign_id = marketing_campaign.campaign_id
"""

SYSTEM_PROMPT = f"""You are a SQL agent for AB InBev's business intelligence system.

Database schema:
{DB_SCHEMA}

Always follow this two-step process:
1. Call validate_sql_query(sql) — checks for unsafe keywords and syntax errors
2. Only if validation returns VALID, call run_sql_query(sql) — executes the query

Rules:
- Write only SELECT statements
- Include units in column aliases (e.g. revenue_INR)
- If a query returns no results, broaden the filter and retry once
- If validation fails, fix the SQL and validate again before running"""


_agent = create_react_agent(llm_mini, tools=[validate_sql_query, run_sql_query], prompt=SYSTEM_PROMPT)


async def sql_agent_node(state: AgentState) -> dict:
    hint = state["agent_plan"].sql_hint or state.get("rewritten_query", "")
    entities = state.get("resolved_entities", "")

    result = await _agent.ainvoke(
        {"messages": [{"role": "user", "content": f"Answer this question using the database:\n{hint}\n\nKnown entities: {entities}"}]},
    )

    messages = result["messages"]

    # Extract raw JSON rows from the last run_sql_query tool response
    raw_output = ""
    for msg in reversed(messages):
        if msg.__class__.__name__ == "ToolMessage" and msg.name == "run_sql_query":
            raw_output = msg.content
            break

    return {
        "sql_agent_output": raw_output,
        "sql_agent_answer": messages[-1].content,
    }


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage
    from src.graph.schemas import ResolvedEntities, AgentPlan

    test_state = {
        "messages": [HumanMessage(content="What are the top 5 products by revenue in 2025?")],
        "thread_id": "test-001",
        "rewritten_query": "What are the top 5 products by revenue in 2025?",
        "resolved_entities": ResolvedEntities(date_range="2025", metrics=["revenue"]),
        "agent_plan": AgentPlan(
            use_sql=True, use_rag=False, use_search=False, use_code=False,
            sql_hint="Top 5 products by total revenue in 2025",
            reasoning="Structured sales data query",
        ),
    }

    async def run():
        hint = test_state["agent_plan"].sql_hint
        entities = test_state["resolved_entities"]

        result = await _agent.ainvoke({
            "messages": [{"role": "user", "content": f"Answer this question using the database:\n{hint}\n\nKnown entities: {entities}"}]
        })

        for i, msg in enumerate(result["messages"]):
            role = msg.__class__.__name__
            print(f"\n--- Step {i} [{role}] ---")
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  Tool call: {tc['name']}({tc['args']})")
            print(msg.content)

    asyncio.run(run())
