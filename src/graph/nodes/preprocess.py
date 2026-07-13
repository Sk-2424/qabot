from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field

from src.config import llm_mini
from src.graph.schemas import PreprocessorOutput
from src.graph.state import AgentState


SYSTEM_PROMPT = """You are the pre-processor for an AB InBev business intelligence assistant.

Follow these steps in order:

STEP 1 — REWRITE the query:
- Fix typos and grammar
- Resolve aliases: "bud" → "Budweiser", "corona" → "Corona", "MoM" → "month-over-month", "ROI" → "return on investment"
- Normalize to clear English internally (even if the original is in Hindi, Spanish, etc.)
- Use conversation history to resolve pronouns and references (e.g. "those products", "that region", "what about 2023?")

STEP 2 — DETECT the original language (ISO 639-1 code: "en", "hi", "es", etc.)

STEP 3 — CLASSIFY the intent. Use exactly one of:

- "greeting"
  → hello, hi, thanks, how are you, what can you do, introduce yourself, etc.

- "out_of_scope"
  → ONLY for questions that have absolutely nothing to do with business, beverages, or AB InBev.
  → Examples: "Who won the cricket match?", "What is the capital of France?", "Tell me a joke", "What is 2+2?"
  → DO NOT mark as out_of_scope if the question touches: sales, revenue, inventory, products, brands, campaigns,
     distributors, documents, reports, strategy, market trends, competitors, beer/beverage industry, or anything
     that could be answered using business data or documents.

- "needs_clarification"
  → The question is so vague that it is impossible to answer without more information.
  → Example: "show me data" or "give me numbers" with no context at all.
  → DO NOT use this as a safety net. If the question is reasonable and answerable, classify it as "valid".

- "valid"
  → Any business question — even if it requires internet search or document lookup.
  → When in doubt, always prefer "valid" over "out_of_scope" or "needs_clarification".
  → Examples of valid questions:
     - "What is AB InBev's marketing strategy for 2025?" (document question)
     - "What are beer market trends in India?" (search question)
     - "Which distributor had the highest sales?" (SQL question)
     - "Plot revenue by brand" (chart question)
     - "What did the meeting minutes say about Q2?" (RAG question)
     - "Who are AB InBev's main competitors?" (search question)

STEP 4 — EXTRACT entities (only for valid queries):
- products, campaigns, distributors, regions, cities, date ranges, metrics

STEP 5 — WRITE a direct_reply (in the user's original language) for non-valid intents:
- greeting            → friendly response + brief list of what the assistant can help with
- out_of_scope        → politely say this is outside your scope, and give 2-3 examples of what you CAN help with
- needs_clarification → ask one specific clarifying question to unblock the request
- valid               → leave direct_reply empty

AB InBev assistant scope: sales, revenue, inventory, marketing campaigns, product data, distributor info,
annual reports, strategy documents, industry trends, competitor analysis, charts and analytics."""


async def preprocessor_node(state: AgentState) -> dict:
    llm = llm_mini.with_structured_output(PreprocessorOutput)

    # Last 5 messages for context, excluding the current query
    history = state["messages"][:-1][-5:]
    current_query = state["messages"][-1].content

    history_text = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in history
    ) or "(no previous conversation)"

    user_prompt = f"""Previous conversation:
{history_text}

Current user query: {current_query}

Process this query following the 5 steps."""

    result: PreprocessorOutput = await llm.ainvoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ])

    updates = {
        "intent_type": result.intent_type,
        "rewritten_query": result.rewritten_query,
        "resolved_entities": result.resolved_entities,
        "clarification_question": result.clarification_question,
        "response_language": result.response_language,
    }

    # For non-valid intents the reply is already generated — set final_answer so graph routes to END
    if result.intent_type != "valid":
        updates["final_answer"] = result.direct_reply
        updates["messages"] = [AIMessage(content=result.direct_reply)]

    return updates


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage as HM

    test_state = {
        "messages": [HM(content="tell me who won the fifa world cup 2025")],
        "thread_id": "test-001",
    }

    result = asyncio.run(preprocessor_node(test_state))
    print(result)