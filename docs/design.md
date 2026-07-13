# AB InBev BI Agent — Design Notes

## Data Generation

**Structured data** — 5 synthetic CSVs generated to represent realistic AB InBev business operations:
`sales`, `product_master`, `inventory`, `marketing_campaign`, `distributor_master`. Loaded into SQLite via `build_db.py`.

**Unstructured data** — 5 synthetic PDF documents covering the annual report, marketing strategy, inventory SOP, meeting minutes, and Budweiser Magnum product launch note. Chunked by markdown section headers and indexed into ChromaDB via `build_vector_store.py`.

Both are generated using ChatGPT

## POC Simplifications

For prototype. Several production-grade components were intentionally replaced with simpler equivalents to keep the build focused on the agent logic rather than infrastructure.

| Component | POC choice | Production alternative |
|---|---|---|
| Structured database | SQLite (file-based, zero setup) | PostgreSQL / Snowflake / BigQuery |
| Vector store | ChromaDB (local on disk) | Pinecone / Weaviate / Azure AI Search |
| Embeddings | text-embedding-ada-002 / text-embedding-3-small | Same model, but via a managed endpoint with autoscaling |
| Web search | Tavily API | Bing Search API / SerpAPI with caching layer |
| Conversation memory | `MemorySaver` (in-process, lost on restart) | `PostgresSaver` for persistence across restarts |
| Code execution | `subprocess.run` with 10s timeout | Isolated container / E2B sandbox for stronger security boundaries |
| UI | Streamlit (single-process, single-user) | FastAPI backend + React frontend for multi-user support |
| Auth / multi-tenancy | None — single shared session | JWT-based user auth with per-user thread isolation |

The agent architecture itself (LangGraph graph, node logic, routing, structured outputs) is production-ready and would carry over unchanged. Only the infrastructure layer would need to be swapped.

Other important things like observability, evaluation, caching layer has not been implemented in this.

---

## Architecture

```
User Query
    │
    ▼
[Preprocessor]  ── GPT-4o-mini
  Intent classification, query rewriting, entity extraction
  greeting / out-of-scope / needs-clarification → direct reply → END
    │ valid
    ▼
[Orchestrator]  ── GPT-4o
  Emits AgentPlan: {use_sql, use_rag, use_search, use_code, hints}
    │
    ▼  parallel fan-out (LangGraph Send API)
  [SQL Agent] [RAG Agent] [Search Agent]  ── GPT-4o-mini each
    │              │             │
    └──────────────┴─────────────┘
                   │ converge → phase2_router (pure Python)
                   ▼
           use_code + data exists?
               │ yes        │ no
               ▼            ▼
         [Code Agent]  [Synthesizer]  ── GPT-4o
         (GPT-4o-mini)      │
               │            │
               └────────────┘
                       │
                  [Validator]  ── GPT-4o-mini
                  pass → END
                  fail (< 2 retries) → Orchestrator
                  fail (exhausted)   → Graceful Fallback → END
```


## Node Functionality

| Node | Model | What it does |
|---|---|---|
| **Preprocessor** | GPT-4o-mini | Rewrites query (typos, aliases), detects language, classifies intent, extracts entities. For greetings / out-of-scope / clarification: writes reply directly to state and exits — no downstream nodes run. |
| **Orchestrator** | GPT-4o | Emits a single `AgentPlan` (which agents to call + a focused hint for each). The only routing decision in the pipeline; all downstream flow is deterministic from here. On retry, receives `validation_issues` and adjusts the plan. |
| **SQL Agent** | GPT-4o-mini | ReAct loop: generates SELECT query → validates (syntax + blocklist) → executes on read-only SQLite → summarises result. Retries with a simpler query if the first returns empty. |
| **RAG Agent** | GPT-4o-mini | ReAct loop: embeds `rag_hint`, retrieves top-5 chunks from ChromaDB, summarises with inline source citations. Supports optional doc-type filter (e.g. `annual_report` only). |
| **Search Agent** | GPT-4o-mini | ReAct loop: runs Tavily web search for external / real-time information (trends, competitors, news). Cites source URLs. Rephrases and retries if first results are weak. |
| **Phase 2 Router** | None | Pure Python convergence point. Checks `use_code=True` AND data exists (`sql_agent_output` or `rag_result` non-empty) → routes to Code Agent. Otherwise straight to Synthesizer. |
| **Code Agent** | GPT-4o-mini | ReAct loop: generates pandas/matplotlib Python, executes in subprocess sandbox (10s timeout). Pre-injects `df`, `sql_data`, `rag_text`. Charts returned as `IMAGE_B64:...` string. |
| **Synthesizer** | GPT-4o | Merges all agent results into one markdown answer — tables, units, source citations, 3 follow-up suggestions, in the user's original language. |
| **Validator** | GPT-4o-mini | Checks for empty answers, numeric contradictions, or fabricated entities. Lenient by design — only hard failures trigger a retry. Max 2 retries; then routes to graceful fallback. |
| **Memory** | — | `MemorySaver` checkpointer keyed by `thread_id`. `add_messages` reducer preserves full conversation history; preprocessor reads last 5 messages for context continuity. |

---

## Key Design Decisions

**Single upfront plan, not a supervisor loop** — the orchestrator makes one structured `AgentPlan` decision before any agent runs. A supervisor loop was implemented and discarded: a looping LLM makes N routing decisions, each a new opportunity to hallucinate or re-call the same agent. One structured output enforced by Pydantic eliminates malformed routing entirely.

**Structured output on all decision nodes** — Preprocessor, Orchestrator, and Validator use `.with_structured_output(PydanticModel)`. No string parsing; the model retries until the schema is satisfied. Boolean routing flags are type-safe.

**Code agent guard** — `use_code=True` alone is not enough to run the code agent. The phase2_router also checks that `sql_agent_output` or `rag_result` is non-empty. Prevents chart generation against an empty DataFrame.

**Read-only SQL with blocklist** — SQLite opened with `mode=ro` URI flag. A keyword blocklist (`DROP`, `DELETE`, `INSERT`, etc.) is checked before every query as a second layer. The LLM cannot modify the database.

**Subprocess sandbox for code execution** — generated Python runs in a `subprocess.run` child process with a 10s timeout. Buggy or infinite-loop code cannot corrupt the parent process.

**MemorySaver for multi-turn memory** — in-process checkpointer keyed by `thread_id`. Zero infrastructure for a prototype. Production replacement: `SqliteSaver` (single-instance) or `PostgresSaver` (multi-instance).

---

## Model Selection

| Node | Model | Reason |
|---|---|---|
| Preprocessor | GPT-4o-mini | Structured classification task; mini is sufficient |
| Orchestrator | GPT-4o | Routing errors compound downstream; quality premium justified |
| SQL / RAG / Search / Code agents | GPT-4o-mini | Focused, constrained tasks; cost-efficient |
| Synthesizer | GPT-4o | Final user-facing answer; quality matters most here |
| Validator | GPT-4o-mini | Binary pass/fail against clear criteria |
| Embeddings |text-embedding-3-small (OpenAI) | Document chunking and RAG retrieval |

GPT-4o is used only at the two nodes where output quality directly determines the user's experience or where a wrong decision causes cascading failures. Everything else runs on GPT-4o-mini (~30x cheaper per token).

---

## Cost per Query (OpenAI API)

Pricing reference: GPT-4o at $5/1M input + $15/1M output, GPT-4o-mini at $0.15/1M input + $0.60/1M output.

### Token breakdown by node (typical valid query)

| Node | Model | Input tokens | Output tokens | Cost |
|---|---|---|---|---|
| Preprocessor | GPT-4o-mini | ~700 | ~150 | ~$0.0002 |
| Orchestrator | GPT-4o | ~1,200 | ~200 | ~$0.009 |
| SQL Agent (2 LLM turns) | GPT-4o-mini | ~1,500 | ~300 | ~$0.0004 |
| RAG Agent (2 LLM turns) | GPT-4o-mini | ~3,000 | ~400 | ~$0.0007 |
| Search Agent (2 LLM turns) | GPT-4o-mini | ~2,500 | ~400 | ~$0.0006 |
| Synthesizer | GPT-4o | ~4,000 | ~600 | ~$0.029 |
| Validator | GPT-4o-mini | ~2,000 | ~100 | ~$0.0004 |

The orchestrator and synthesizer together are only 2 of 8 nodes but contribute ~65–70% of total cost — because they use GPT-4o and process the longest contexts.

### Cost by query path

| Query type | Nodes called | Est. input tokens | Est. output tokens | Approx. cost |
|---|---|---|---|---|
| Greeting / Out-of-scope | Preprocessor only | ~700 | ~100 | ~$0.0002 |
| SQL only | Pre + Orch + SQL + Synth + Valid | ~9,000 | ~1,250 | ~$0.04–0.06 |
| RAG only | Pre + Orch + RAG + Synth + Valid | ~11,000 | ~1,450 | ~$0.06–0.09 |
| Search only | Pre + Orch + Search + Synth + Valid | ~10,500 | ~1,350 | ~$0.05–0.08 |
| SQL + Code (chart) | Pre + Orch + SQL + Code + Synth + Valid | ~12,000 | ~1,600 | ~$0.07–0.10 |
| SQL + RAG (hybrid) | Pre + Orch + SQL + RAG + Synth + Valid | ~15,000 | ~1,800 | ~$0.09–0.14 |
| With one retry | Adds full Orch → agents → Synth → Valid cycle | +~8,000 | +~1,000 | +50–80% |

*Assumes 5-message conversation history, average query length, and no tool retries inside sub-agents.*

### Monthly cost estimate

| Volume | Query mix assumption | Est. monthly cost |
|---|---|---|
| 500 queries/month | 60% SQL, 20% RAG, 20% hybrid | ~$30–45 |
| 1,000 queries/month | 60% SQL, 20% RAG, 20% hybrid | ~$60–90 |
| 1,000 queries/month | Heavy hybrid + chart usage | ~$100–140 |

Retry rate has the biggest impact on cost. A 20% retry rate on 1,000 queries adds ~$12–20/month. Keeping the validator lenient (current design) minimises unnecessary retries.

---

## Latency

| Node | Typical time |
|---|---|
| Preprocessor | 1–2s |
| Orchestrator | 3–5s |
| SQL / RAG / Search agents | 2–6s each (run in parallel) |
| Code agent | 4–8s |
| Synthesizer | 5–10s |
| Validator | 1–2s |

**Greeting / OOS:** 1–2s — preprocessor writes the reply directly to state and the graph exits at END. No downstream nodes run.

**Valid query (no retry):** 13–25s — minimum 5 nodes in sequence, each with at least one LLM call. Sub-agents run in parallel, so wall-clock = slowest single agent, not their sum.

**With retry:** +15–25s per retry cycle.


