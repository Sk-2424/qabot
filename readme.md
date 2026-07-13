# AB InBev Business Intelligence Assistant

An enterprise-grade conversational Q&A agent built on LangGraph for the AB InBev AI Engineer Assessment. It answers business questions by routing intelligently across a SQL database, internal documents, live web search and code agent for generating charts — with multi-turn memory, answer validation, and a Streamlit chat UI.

---

## Architecture

The system uses an **orchestrator + 2-phase fan-out** pattern. A single upfront LLM decision selects which agents to run; those agents then execute in parallel, converge, and pass results to a synthesizer and validator.

![Agent Graph](static_data/test/graph.png)

```
User Query
    │
    ▼
[Preprocessor]  ── GPT-4o-mini
   Intent classification, query rewriting, entity extraction
   Non-valid intents (greeting / out-of-scope / needs-clarification) → direct reply → END
    │
    ▼
[Orchestrator]  ── GPT-4o
   Emits a structured AgentPlan: {use_sql, use_rag, use_search, use_code, hints...}
    │
    ▼  fan-out via LangGraph Send API (parallel)
   ┌──────────┬──────────┬──────────┐
   ▼          ▼          ▼
[SQL Agent] [RAG Agent] [Search Agent]  ── GPT-4o-mini each
   │          │          │
   └──────────┴──────────┘
              │  converge
              ▼
        [Phase-2 Router]  ── pure Python
          use_code=True AND data exists?
              │         │
              ▼         ▼
        [Code Agent]  [Synthesizer]
          ── GPT-4o-mini      ── GPT-4o
                │
                ▼
          [Synthesizer]
                │
                ▼
          [Validator]  ── GPT-4o-mini
          pass → END
          fail + retries left → Orchestrator (retry with issues)
          fail + exhausted    → Graceful Fallback → END
```

---

## Data Sources

### Structured (SQLite)
| Table | Description |
|---|---|
| `sales` | Transactional sales records — revenue, profit, units, region, channel |
| `product_master` | Product metadata — brand, category, package size, ABV, price |
| `inventory` | Warehouse stock levels, reorder status |
| `marketing_campaign` | Campaign budgets, spend, ROI, region targeting |
| `distributor_master` | Distributor profiles, type, status |

### Unstructured (ChromaDB vector store)
| Document | Contents |
|---|---|
| `Annual_Report_2025.pdf` | Executive summary, regional performance, KPIs, future outlook |
| `Marketing_Strategy_2025.pdf` | Vision, objectives, campaign strategies, digital plan |
| `Meeting_Minutes_April_2025.pdf` | Sales review, marketing updates, action items |
| `Inventory_SOP_2025.pdf` | Warehouse operations, replenishment, KPIs |
| `Product_Launch_Note_Budweiser_Magnum_2025.pdf` | Go-to-market strategy, distribution plan, success metrics |

---

## Project Structure

```
QA_Chatbot/
├── app.py                          # Streamlit chat UI (entry point)
├── setup_data.py                   # One-time data preparation script
├── requirements.txt
├── .env.example
├── src/
│   ├── config.py                   # Azure OpenAI client instances
│   ├── data/
│   │   ├── build_db.py             # CSVs → SQLite
│   │   └── build_vector_store.py   # PDFs → ChromaDB
│   └── graph/
│       ├── state.py                # AgentState TypedDict
│       ├── schemas.py              # Pydantic models (AgentPlan, etc.)
│       ├── graph.py                # LangGraph assembly + compile
│       └── nodes/
│           ├── preprocess.py       # Intent classification, entity extraction
│           ├── orchestrator.py     # Agent planning (structured output)
│           ├── sql_agent.py        # Text-to-SQL → SQLite
│           ├── rag_agent.py        # Vector search → ChromaDB
│           ├── search_agent.py     # Web search (Tavily)
│           ├── code_agent.py       # Python execution (charts, metrics)
│           ├── synthesizer.py      # Merge results → final answer
│           └── validator.py        # Answer quality check + retry
│       └── tools/
│           ├── sql_tools.py        # run_sql_query, validate_sql_query
│           ├── rag_tools.py        # search_documents (ChromaDB)
│           ├── search_tools.py     # web_search (Tavily)
│           └── code_tools.py       # execute_python (subprocess sandbox)
├── data/
│   ├── abinbev.db                  # Auto-generated SQLite database
│   └── chroma_db/                  # Auto-generated ChromaDB vector store
└── static_data/
    ├── structured_data/            # Source CSVs
    └── unstructured_data/          # Source PDFs
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your Azure OpenAI credentials:

```bash
cp .env.example .env
```

Required variables:

```
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=<your-api-key>
AZURE_OPENAI_API_VERSION=2024-02-01

GPT_4o_AZURE_DEPLOYMENT=<gpt-4o-deployment-name>
GPT_4o_MODEL=gpt-4o

GPT_4o_mini_AZURE_DEPLOYMENT=<gpt-4o-mini-deployment-name>
GPT_4o_mini_MODEL=gpt-4o-mini

TEXT_EMBEDDING_MODEL=<text-embedding-deployment-name>

TAVILY_API_KEY=<your-tavily-api-key>
```

### 3. Build the data layer (run once)

```bash
python setup_data.py
```

This populates `data/abinbev.db` from the source CSVs and builds the ChromaDB vector store from the PDF documents.

### 4. Launch the app

```bash
streamlit run app.py
```

---

## Agent Routing Logic

The **Orchestrator** decides which agents to run based on the query. Routing is deterministic — the orchestrator emits a structured plan once and all agents read from it.

| Query type | Agents invoked |
|---|---|
| Sales numbers, revenue, inventory, campaigns | SQL only |
| Strategy docs, annual report, meeting minutes | RAG only |
| Market trends, competitors, industry news | Search only |
| "Plot a chart / bar chart / pie chart" | SQL + Code |
| Sales vs document recommendations | SQL + RAG |

**Code agent guard:** `use_code=True` only triggers the code agent if SQL or RAG returned non-empty data. It is never used as a fallback.

---

## Capabilities

| Capability | Implementation |
|---|---|
| Multi-turn conversation | `MemorySaver` checkpointer + `thread_id` per session |
| Multilingual queries | Preprocessor detects language; synthesizer replies in same language |
| Typo correction & alias resolution | Preprocessor (`"bud"` → `"Budweiser"`, `"MoM"` → `"month-over-month"`) |
| SQL safety | Read-only blocklist in `sql_tools.py` — rejects DROP, INSERT, UPDATE, DELETE |
| Answer validation & retry | Validator checks completeness; retries orchestrator up to 2 times |
| Chart generation | Code agent renders matplotlib charts, returned as base64 PNG |
| Source citations | RAG results include `[Source: filename]` inline |
| Graceful degradation | After 2 failed retries, returns a partial answer with caveats |
| Out-of-scope handling | Preprocessor classifies and responds without calling any agents |

---

## Example Queries

```
# SQL
"What are the top 5 products by total revenue?"
"Which region had the highest sales in Q1 2025?"
"Which distributor had the highest discount percentage?"

# RAG
"What does the annual report say about AB InBev's future outlook?"
"What are the key action items from the April 2025 meeting minutes?"
"Summarize the Budweiser Magnum product launch strategy."

# Search
"What are the latest beer market trends in India in 2025?"
"Who are AB InBev's main competitors globally?"

# Chart (SQL + Code)
"Plot a bar chart of total revenue by product."
"Show me a pie chart of campaign spend by region."

# Hybrid (SQL + RAG)
"How does our actual sales performance compare to the annual report recommendations?"

# Greeting
"Hello! What can you help me with?"
```

---

## Models Used

| Node | Model | Reason |
|---|---|---|
| Orchestrator, Synthesizer | GPT-4o | Highest quality for planning and answer generation |
| Preprocessor, SQL, RAG, Search, Code, Validator | GPT-4o-mini | Cost-efficient for focused, structured-output tasks |
| Embeddings | text-embedding-ada-002 | Document chunking and vector search |
