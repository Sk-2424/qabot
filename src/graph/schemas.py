from pydantic import BaseModel, Field
from typing import Literal


class ResolvedEntities(BaseModel):
    products: list[str] = Field(default_factory=list)
    campaigns: list[str] = Field(default_factory=list)
    distributors: list[str] = Field(default_factory=list)
    regions: list[str] = Field(default_factory=list)
    cities: list[str] = Field(default_factory=list)
    date_range: str = Field(default="", description="e.g. 'Q1 2025', 'last 3 months'")
    metrics: list[str] = Field(default_factory=list, description="e.g. revenue, units_sold, ROI")

class AgentPlan(BaseModel):
    use_sql: bool = Field(description="Query structured sales/inventory/campaign/distributor data from SQLite")
    use_rag: bool = Field(description="Search unstructured PDF documents (reports, SOPs, strategy, meeting notes)")
    use_search: bool = Field(description="Search the internet for external/real-time information")
    use_code: bool = Field(description="Run Python code on top of SQL/RAG results (charts, calculations, data transformation)")
    sql_hint: str = Field(default="", description="What to query from structured data")
    rag_hint: str = Field(default="", description="What to search in documents")
    search_query: str = Field(default="", description="Web search query string")
    code_task: str = Field(default="", description="What to compute/visualize using sql_result and rag_result")
    reasoning: str = Field(description="Why these agents were selected")


class PreprocessorOutput(BaseModel):
    intent_type: Literal["greeting", "out_of_scope", "needs_clarification", "valid"]
    rewritten_query: str = Field(description="Rewritten, typo-corrected, alias-resolved query in English")
    resolved_entities: ResolvedEntities = Field(default_factory=ResolvedEntities)
    clarification_question: str = Field(default="", description="Specific question to ask user — only for needs_clarification")
    response_language: str = Field(default="en", description="ISO 639-1 code of the original query language")
    direct_reply: str = Field(default="", description="Ready-to-send reply for greeting/out_of_scope/needs_clarification. Empty for valid.")

class SupervisorDecision(BaseModel):
    next: Literal["sql_agent", "rag_agent", "search_agent", "code_agent", "FINISH"]
    reasoning: str = Field(description="Why this agent was chosen, or why we are done")


class ValidationResult(BaseModel):
    passed: bool = Field(description="True if the answer is complete, consistent, and well-formed")
    issues: str = Field(default="", description="Specific problems found — empty if passed=True")