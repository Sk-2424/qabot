from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from src.config import llm_mini
from src.graph.schemas import ValidationResult
from src.graph.state import AgentState


SYSTEM_PROMPT = """You are a quality-control reviewer for a business intelligence assistant.

You will be given:
1. The user's question
2. The source data retrieved (SQL results, documents, web search, code output)
3. The synthesized answer

Your job: decide if the answer is acceptable.

## Fail the answer (passed=False) ONLY if:
- The answer is empty, says "I don't know", or completely ignores the question
- A specific number in the answer directly contradicts a number in the source data
  (e.g. source says INR 4,820,000 but answer says INR 4.2 million)
- The answer mentions a product, campaign, or distributor that does not appear
  in the source data or resolved entities
- The answer is in the wrong language (source language is provided)

## DO NOT fail for:
- Minor rounding (4,820,000 → ~INR 4.8M is fine)
- Style or formatting preferences
- Missing follow-up suggestions
- Incomplete details when the source data itself is incomplete

Be lenient. Only fail on clear, objective errors. When in doubt, pass."""


async def validator_node(state: AgentState) -> dict:
    query = state.get("rewritten_query", "")
    language = state.get("response_language", "en")
    synthesized_answer = state.get("synthesized_answer", "")
    retry_count = state.get("retry_count", 0)

    source_parts = []
    if state.get("sql_agent_answer"):
        source_parts.append(f"SQL Results:\n{state['sql_agent_answer']}")
    if state.get("rag_result"):
        source_parts.append(f"Document Results:\n{state['rag_result']}")
    if state.get("search_result"):
        source_parts.append(f"Web Search:\n{state['search_result']}")
    code_result = state.get("code_result", "")
    if code_result and not code_result.startswith("IMAGE_B64:"):
        source_parts.append(f"Code Output:\n{code_result}")
    elif code_result.startswith("IMAGE_B64:"):
        source_parts.append("Code Output: [chart generated]")

    source_summary = "\n\n".join(source_parts) if source_parts else "No source data was retrieved."

    entities = state.get("resolved_entities")
    entities_str = entities.model_dump_json() if entities else "{}"

    user_message = f"""User question: {query}
Expected response language: {language}
Resolved entities (valid products/regions/etc.): {entities_str}

---
SOURCE DATA:
{source_summary}

---
SYNTHESIZED ANSWER:
{synthesized_answer}

---
Is this answer acceptable? Check for contradictions, fabricated entities, and completeness."""

    llm = llm_mini.with_structured_output(ValidationResult)
    result: ValidationResult = await llm.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ])

    if result.passed:
        return {
            "validation_passed": True,
            "validation_issues": "",
            "final_answer": synthesized_answer,
            "messages": [AIMessage(content=synthesized_answer)],
        }
    else:
        return {
            "validation_passed": False,
            "validation_issues": result.issues,
            "retry_count": retry_count + 1,
        }


async def graceful_fallback_node(state: AgentState) -> dict:
    query = state.get("rewritten_query", "")
    issues = state.get("validation_issues", "")

    parts = []
    if state.get("sql_agent_answer"):
        parts.append(f"**Database findings:**\n{state['sql_agent_answer']}")
    if state.get("rag_result"):
        parts.append(f"**Document findings:**\n{state['rag_result']}")
    if state.get("search_result"):
        parts.append(f"**Web search findings:**\n{state['search_result']}")

    raw_data = "\n\n".join(parts) if parts else "No data was retrieved."

    answer = f"""I was unable to generate a fully verified answer for your question after multiple attempts.

**Your question:** {query}

Here is the raw information that was retrieved — please review it directly:

{raw_data}

*Note: The automated quality check identified the following concern: {issues}*

Please try rephrasing your question or asking a more specific follow-up."""

    return {
        "final_answer": answer,
        "validation_passed": False,
        "messages": [AIMessage(content=answer)],
    }


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage as HM
    from src.graph.schemas import ResolvedEntities, AgentPlan

    # Test 1: answer that should PASS
    test_state_pass = {
        "messages": [HM(content="What was Budweiser revenue in Q1 2025?")],
        "thread_id": "test-001",
        "rewritten_query": "What was Budweiser revenue in Q1 2025?",
        "response_language": "en",
        "resolved_entities": ResolvedEntities(products=["Budweiser"], date_range="Q1 2025", metrics=["revenue"]),
        "agent_plan": AgentPlan(use_sql=True, use_rag=False, use_search=False, use_code=False, reasoning="SQL lookup"),
        "sql_agent_answer": "Budweiser revenue in Q1 2025 was INR 4,820,000. (Source: SQL database)",
        "sql_agent_output": "",
        "rag_result": "",
        "search_result": "",
        "code_result": "",
        "synthesized_answer": "**Budweiser** achieved revenue of approximately **INR 4.8 million** in Q1 2025.\n\n**Sources:** SQL database",
        "retry_count": 0,
    }

    # Test 2: answer that should FAIL (wrong number)
    test_state_fail = {
        **test_state_pass,
        "synthesized_answer": "**Budweiser** achieved revenue of approximately **INR 2.1 million** in Q1 2025.\n\n**Sources:** SQL database",
    }

    async def run():
        import time

        print("=== Test 1: Should PASS ===")
        start = time.perf_counter()
        result = await validator_node(test_state_pass)
        print(f"passed={result['validation_passed']}")
        print(f"issues={result.get('validation_issues', '')}")
        print(f"Time: {time.perf_counter() - start:.2f}s")

        print("\n=== Test 2: Should FAIL (wrong number) ===")
        start = time.perf_counter()
        result = await validator_node(test_state_fail)
        print(f"passed={result['validation_passed']}")
        print(f"issues={result.get('validation_issues', '')}")
        print(f"retry_count={result.get('retry_count', 'not set')}")
        print(f"Time: {time.perf_counter() - start:.2f}s")

        print("\n=== Test 3: Graceful fallback ===")
        fallback_state = {**test_state_fail, "validation_issues": "Answer states INR 2.1M but source data shows INR 4.82M"}
        result = await graceful_fallback_node(fallback_state)
        print(result["final_answer"])

    asyncio.run(run())
