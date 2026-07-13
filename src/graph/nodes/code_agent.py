import json

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from src.config import llm_mini
from src.graph.state import AgentState
from src.graph.tools.code_tools import execute_python

SYSTEM_PROMPT = """You are a Python data analysis agent for AB InBev's business intelligence system.

You receive a task and access to pre-loaded data:
- `df`       : pandas DataFrame from SQL results (may be empty if no SQL was run)
- `sql_data` : raw list of dicts from SQL results
- `rag_text` : text output from RAG agent (may be empty)

Use the execute_python tool to run Python code.

For charts:
- Use matplotlib to create the chart
- Call _encode_current_figure() at the end and print the result
- Example: print(_encode_current_figure())

For metrics/calculations:
- Use pandas on `df` for aggregations, rankings, growth rates
- Print all results clearly with labels

Rules:
- Always print your final output — return values are not captured, only stdout
- Write clean, concise code — no unnecessary steps
- If df is empty and the task requires SQL data, explain that no data is available
- Check df.columns before accessing columns to avoid KeyError"""


async def code_agent_node(state: AgentState) -> dict:
    sql_json = state.get("sql_agent_output", "")
    rag_text = state.get("rag_result", "")
    code_task = state["agent_plan"].code_task or state.get("rewritten_query", "")

    # Show agent a preview of available data so it knows column names
    preview = ""
    if sql_json:
        try:
            rows = json.loads(sql_json)
            preview = f"\nSQL data preview (first 3 rows):\n{json.dumps(rows[:3], indent=2)}"
        except Exception:
            pass

    bound_execute = _bind_execute_python(sql_json, rag_text)

    agent = create_react_agent(llm_mini, tools=[bound_execute], prompt=SYSTEM_PROMPT)

    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": f"Task: {code_task}{preview}"}]},
    )

    if bound_execute._last_image["data"]:
        return {
            "code_result": bound_execute._last_image["data"],
        }

    return {
        "code_result": result["messages"][-1].content,
    }


def _bind_execute_python(sql_json: str, rag_text: str):
    """Return a bound execute_python tool with data pre-filled.

    When the tool output contains IMAGE_B64, the full image is stored in
    _last_image["data"] and a short acknowledgment is returned to the LLM
    to avoid sending ~10k base64 tokens back into the context window.
    """
    _last_image = {"data": ""}

    @tool
    def execute_python_bound(code: str) -> str:
        """Execute Python code for data analysis or chart generation.

        Pre-injected variables available:
        - df        : pandas DataFrame from SQL results
        - sql_data  : raw list of dicts from SQL results
        - rag_text  : text from RAG agent

        For charts, call print(_encode_current_figure()) after creating the plot.
        Print all output you want returned.

        Args:
            code: Python code to execute.
        """
        result = execute_python.invoke({"code": code, "sql_json": sql_json, "rag_text": rag_text})
        if "IMAGE_B64:" in result:
            _last_image["data"] = result
            return "Chart generated successfully. The image is ready."
        return result

    execute_python_bound._last_image = _last_image
    return execute_python_bound


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage
    from src.graph.schemas import ResolvedEntities, AgentPlan

    sample_sql_output = json.dumps([
        {"product_name": "Budweiser", "total_revenue_INR": 4820000, "region": "North"},
        {"product_name": "Corona", "total_revenue_INR": 3200000, "region": "South"},
        {"product_name": "Stella Artois", "total_revenue_INR": 2750000, "region": "West"},
    ])

    test_state = {
        "messages": [HumanMessage(content="Plot a bar chart of revenue by product")],
        "thread_id": "test-001",
        "rewritten_query": "Plot a bar chart of revenue by product",
        "resolved_entities": ResolvedEntities(),
        "sql_agent_output": sample_sql_output,
        "rag_result": "",
        "agent_plan": AgentPlan(
            use_sql=True, use_rag=False, use_search=False, use_code=True,
            code_task="Plot a bar chart showing total revenue (INR) by product name",
            reasoning="User asked for a chart",
        ),
    }

    async def run():
        import time

        # Stream each step so we can see what the agent is doing
        sql_json = test_state["sql_agent_output"]
        bound_execute = _bind_execute_python(sql_json, "")
        agent = create_react_agent(llm_mini, tools=[bound_execute], prompt=SYSTEM_PROMPT)

        step = 0
        async for chunk in agent.astream(
            {"messages": [{"role": "user", "content": "Plot a bar chart showing total revenue (INR) by product name\nSQL data preview:\n" + sql_json}]}
        ):
            step += 1
            for node, data in chunk.items():
                for msg in data.get("messages", []):
                    role = msg.__class__.__name__
                    print(f"\n--- Step {step} [{node}] [{role}] ---")
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            print(f"  Tool: {tc['name']}")
                            print(f"  Code:\n{tc['args'].get('code', '')[:300]}")
                    elif msg.content:
                        print(msg.content[:300])

        start = time.perf_counter()
        result = await code_agent_node(test_state)
        elapsed = time.perf_counter() - start
        print(f"\nTotal time: {elapsed:.2f}s")

        output = result["code_result"]
        if "IMAGE_B64:" in output:
            import base64
            import os
            out_path = "/Users/20044257/Documents/Data Science/QA_Chatbot/static_data/test/test_chart.png"
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            b64 = output.split("IMAGE_B64:")[1].strip()
            with open(out_path, "wb") as f:
                f.write(base64.b64decode(b64))
            print(f"Chart saved to {out_path}")
        else:
            print(output)

    asyncio.run(run())
