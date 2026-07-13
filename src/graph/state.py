from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage
from src.graph.schemas import ResolvedEntities, AgentPlan


class AgentState(TypedDict):
    # Conversation history (append-only via add_messages reducer)
    messages: Annotated[list[AnyMessage], add_messages]
    thread_id: str

    # Pre-processor outputs
    intent_type: Literal["greeting", "out_of_scope", "needs_clarification", "valid"]
    rewritten_query: str
    resolved_entities: ResolvedEntities
    clarification_question: str
    response_language: str

    # Orchestrator output — single upfront plan for all sub-agents
    agent_plan: AgentPlan

    # Sub-agent results
    sql_agent_output: str   # raw JSON rows — used by code agent
    sql_agent_answer: str   # natural language summary of SQL results
    rag_result: str
    search_result: str
    code_result: str

    # Synthesis + Validation
    synthesized_answer: str
    validation_passed: bool
    validation_issues: str
    retry_count: int

    # Final output sent to the user
    final_answer: str
