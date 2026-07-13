from langchain_core.messages import SystemMessage, HumanMessage

from src.config import llm_main
from src.graph.state import AgentState

SYSTEM_PROMPT = """You are a senior business intelligence analyst at AB InBev. Your job is to synthesize findings from multiple data sources into a single, clear, professional answer.

## Output format
- Use markdown: headers, bullet points, bold for key numbers
- Always include units on numeric values (INR, %, units, etc.)
- Use a markdown table when presenting 3+ rows of structured data
- Cite sources inline: (Source: filename.docx) or (Source: SQL database)
- State assumptions or data limitations briefly at the end if relevant

## Required sections (include only what is relevant)
1. **Direct answer** — one sentence addressing the question
2. **Details** — supporting data, tables, charts reference
3. **Sources** — list of sources used
4. **Suggested follow-ups** — exactly 3 follow-up questions the user might want to ask next

## Language
Respond in the language specified. If the language is English, write naturally. For other languages, keep technical terms (SQL column names, product names) in English.

## What to skip
- Do not repeat the user's question back
- Do not mention which internal agents were used
- Do not include empty sections"""


async def synthesizer_node(state: AgentState) -> dict:
    query = state.get("rewritten_query", "")
    language = state.get("response_language", "en")
    plan = state.get("agent_plan")

    # Collect only the results that were actually produced
    context_parts = []

    sql_answer = state.get("sql_agent_answer", "")
    if sql_answer:
        context_parts.append(f"## Database Results\n{sql_answer}")

    rag_result = state.get("rag_result", "")
    if rag_result:
        context_parts.append(f"## Internal Documents\n{rag_result}")

    search_result = state.get("search_result", "")
    if search_result:
        context_parts.append(f"## Web Search\n{search_result}")

    code_result = state.get("code_result", "")
    if code_result and not code_result.startswith("IMAGE_B64:"):
        context_parts.append(f"## Analysis / Calculations\n{code_result}")
    elif code_result.startswith("IMAGE_B64:"):
        context_parts.append("## Chart\nA chart has been generated and is attached.")

    if not context_parts:
        context_parts.append("No data was retrieved from any source.")

    context = "\n\n".join(context_parts)

    user_message = f"""User question: {query}

Respond in language: {language}

---

{context}

---

Synthesize all of the above into a single, well-structured answer following the format in your instructions."""

    response = await llm_main.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ])

    synthesized = response.content

    return {
        "synthesized_answer": synthesized,
        "final_answer": synthesized,
    }


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage as HM
    from src.graph.schemas import ResolvedEntities, AgentPlan

    test_state = {
        "messages": [HM(content="Which product had the highest revenue last quarter?")],
        "thread_id": "test-001",
        "rewritten_query": "Which product had the highest revenue last quarter?",
        "response_language": "en",
        "resolved_entities": ResolvedEntities(),
        "agent_plan": AgentPlan(
            use_sql=True, use_rag=False, use_search=False, use_code=False,
            reasoning="SQL lookup",
        ),
        "sql_agent_answer": "Budweiser had the highest revenue of INR 4,820,000 in Q3 2024, followed by Corona at INR 3,200,000 and Stella Artois at INR 2,750,000. (Source: SQL database)",
        "sql_agent_output": "",
        "rag_result": "",
        "search_result": "",
        "code_result": "",
    }

    async def run():
        import time
        start = time.perf_counter()
        result = await synthesizer_node(test_state)
        print(result["final_answer"])
        print(f"\nTotal time: {time.perf_counter() - start:.2f}s")

    asyncio.run(run())
