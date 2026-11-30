# A.R.T.E.M.I.S. 🏹

**Adaptive Retrieval & Tool-Enabled Multimodal Intelligence System**

[![CI](https://github.com/Anshumanv28/A.R.T.E.M.I.S/actions/workflows/ci.yml/badge.svg)](https://github.com/Anshumanv28/A.R.T.E.M.I.S/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **A multi-agent RAG system that routes natural language queries to specialist agents — search your knowledge base (semantic, keyword, hybrid, or multi-hop graph), ingest documents, search the web, and manage collections, with optional multi-tenant auth and conversation memory, all via a single interface.**

---

## Screenshots

**Chat with Supervisor trace** — a query routed to the `rag_search` sub-agent, with the expanded tool-call trace showing the real retrieval result.

![Chat with Supervisor trace](docs/screenshots/chat-supervisor-trace.jpg)

**Ops dashboard** — live system status, collections, and the latest automated eval run (routing accuracy, tool-selection accuracy, token usage, cost).

![Ops dashboard](docs/screenshots/ops-dashboard.jpg)

**API docs (Swagger/OpenAPI)** — the FastAPI backend's interactive API reference.

![Swagger API docs](docs/screenshots/api-swagger.jpg)

---

## What is A.R.T.E.M.I.S.?

A.R.T.E.M.I.S. is a **Supervisor-based multi-agent RAG framework** built on LangGraph. It takes a user query, classifies it with a lightweight LLM call, and dispatches it to the right specialist agent — each with its own focused toolset and system prompt.

**Four specialist agents, one Supervisor:**

```
User query
│
▼
Supervisor ──── single LLM classification call
│
├──► rag_search            → semantic / keyword / hybrid / graph search across knowledge base
├──► ingestion             → ingest documents, optionally extracting a knowledge graph too
├──► collection_management → create / delete / list Qdrant collections
├──► web_search            → search the public web (Tavily) -- only offered when TAVILY_API_KEY is set
└──► direct                → answer directly, no tools needed
```

Each sub-agent runs its own **ReAct loop** (plan → tool → plan → answer) with only the tools it needs — keeping reasoning tight and costs low.

**Extensible by design** — `web_search` itself started as exactly this kind of addition (see `artemis/agent/agents/web_search_agent.py` for the full pattern: filtered registry + a focused prompt). Add your own (browser, SQL, ...) the same way:

```python
supervisor.register_agent("sql_query", build_sql_agent(config, registry, system_context), "Query the SQL database")
```

---

## Why A.R.T.E.M.I.S. over a vector-only RAG stack?

Most RAG tools (RAGFlow, AnythingLLM, a bare LangGraph example) stop at semantic
search over chunks. That falls flat on questions that depend on *relationships*
between facts spread across documents — plain vector similarity has no way to
connect them. For example, given three unrelated documents stating "Project
Apollo is managed by Team Alpha," "Team Alpha reports to Director Sarah," and
"Project Apollo uses PostgreSQL," ask:

> *Which services are used by projects managed by teams reporting to Sarah?*

A.R.T.E.M.I.S.'s `search_documents(search_mode="graph")` traverses
`Sarah → Team Alpha → Project Apollo → PostgreSQL` through a Neo4j-backed
knowledge graph built during ingestion — see `scripts/demo_graphrag.py` for this
exact scenario run end-to-end. Vector search alone retrieves the three
documents; it doesn't connect them.

That multi-hop retrieval mode, combined with the Supervisor's per-query routing
across semantic / keyword / hybrid / graph search (plus ingestion, collection
management, and web search) through one classification call, is the concrete
answer to "why this and not another RAG framework" — not a longer feature list.

---

## What's built

### RAG layer

- ✅ **File ingestion** — CSV, PDF, DOCX, Markdown, plain text
- ✅ **Chunking strategies** — fixed, fixed_overlap, csv_row, semantic, agentic (LLM-driven)
- ✅ **Retrieval** — semantic, keyword (BM25), and hybrid (semantic + BM25) search via Qdrant, with optional cross-encoder reranking
- ✅ **Multi-collection** — agent routes between artemis_system_docs and artemis_user_docs by task
- ✅ **CSV schema converters** — RESTAURANT, TRAVEL schemas
- ✅ **GraphRAG** (`artemis/graph/`, optional via `NEO4J_*` env vars) — a fourth `search_mode`, `"graph"`, for multi-hop questions a single chunk can't answer. `ingest_file(extract_graph=true)` runs LLM-based entity/relationship extraction into a Neo4j graph; `search_documents(search_mode="graph")` entity-links the query and traverses a few hops, returning evidence like `"Team Alpha manages Project Apollo; Project Apollo uses PostgreSQL"` in the exact same `{text, score, metadata}` shape as every other search mode. Graph data is tenant-scoped by property (AuraDB free tier has one database, so isolation is `tenant_id`-filtered, not separate databases). See `scripts/demo_graphrag.py` for a worked example reproducing the multi-hop scenario from the project's own design-review doc.

### Agent layer (v2)

- ✅ **Supervisor** — lightweight LLM router, no tool loop, classifies and dispatches
- ✅ **SubAgentGraph** — reusable ReAct sub-agent base class, filtered registry per agent
- ✅ **Four sub-agents**: `rag_search`, `ingestion`, `collection_management`, and `web_search` (public web via Tavily — only registered, and only routable, when `TAVILY_API_KEY` is set; otherwise the Supervisor never offers it as a route)
- ✅ **SystemContext** — live Qdrant collection metadata injected into each agent's prompt
- ✅ **run_agent_v2()** — Supervisor entrypoint, backwards-compatible with v1
- ✅ **--v2 CLI flag** — opt-in to Supervisor architecture

### Tooling & evaluation

- ✅ **MCP server** (`artemis/mcp/`) — exposes the same `ToolRegistry` over the Model Context Protocol with least-privilege scopes (`rag_search`, `ingestion`, `collection_management`, `web_search`, `full`) that reuse the sub-agents' own tool allow-lists verbatim; requesting an out-of-scope tool returns an explicit error instead of silently succeeding. `--scope web_search` exposes nothing (not an error) until `TAVILY_API_KEY` is set.
- ✅ **Agent eval harness** (`artemis/eval/`, `scripts/eval_agent.py`) — runs a golden dataset end-to-end against the live Supervisor, reporting task success rate, routing/tool-selection accuracy, step count, and per-case token/cost usage; re-run after any planner or prompt change to catch regressions
- ✅ **Retrieval benchmark** (`scripts/benchmark_retrieval.py`) — compares semantic/keyword/hybrid/hybrid+rerank on Recall@5, Recall@10, and MRR against a labeled dataset, over an embedded in-memory Qdrant instance (no server required); also runs as a CI regression guard (`tests/test_retrieval_benchmark.py`)
- ✅ **Request-level observability** — per-tool call duration, Supervisor routing vs. agent-execution latency, and token/cost metrics surfaced in the `/query` API response
- ✅ **API-key auth + multi-tenant isolation** (`artemis/auth.py`) — optional per-key auth on every endpoint except `/health`; per-tenant namespacing of collection management (list/get/create/clear/delete) *and* search/ingestion (each tenant gets its own pair of Qdrant collections, one shared embedding model); per-tenant rate limiting on `/query`
- ✅ **Conversation memory** (`artemis/memory.py`) — SQLite-backed server-side history keyed by `(tenant_id, conversation_id)`; pass a `conversation_id` back to `/query` to continue a conversation without resending `message_history`, persisted across server restarts
- ✅ **Ops dashboard** (Dashboard tab in `frontend/`) — read-only system status, Qdrant collection browser, and eval metrics (success rate, failure breakdown, per-case pass/fail) backed by `GET /status`, `/collections`, `/eval/latest`

### Also included

- ✅ **Legacy v1 agent** (AgentGraph, run_agent) — still works, not removed
- ✅ **Per-agent prompt classes** (RAGSearchPrompt, IngestionPrompt, CollectionManagementPrompt, WebSearchPrompt, SupervisorPrompt)

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/Anshumanv28/A.R.T.E.M.I.S.git
cd A.R.T.E.M.I.S
pip install -e .

# 2. Set environment variables
cp .env.example .env
# Edit .env with your keys (see Configuration below)

# 3. Run the agent (v2 — Supervisor architecture)
python -m artemis.agent.run --v2

# Or single query
python -m artemis.agent.run "What does the document say about X?" --v2
```

Use `pip install -e .` from the repo root (recommended). The repo also contains a `requirements.txt` lockfile; it may include Windows-only packages and can fail on Linux — prefer `pip install -e .`.

---

## Configuration

Create a `.env` file in the project root:

```env
# LLM — at least one required
GROQ_API_KEY=your-groq-api-key
OPENAI_API_KEY=your-openai-api-key   # alternative to Groq

# Qdrant — required
QDRANT_URL=your-qdrant-url
QDRANT_API_KEY=your-qdrant-api-key
```

**Getting Qdrant credentials:**

- **Cloud (recommended):** sign up at [cloud.qdrant.io](https://cloud.qdrant.io), create a free cluster, copy the URL + API key
- **Local:** `docker run -p 6333:6333 qdrant/qdrant` then use `QDRANT_URL=http://localhost:6333`

Everything above is required to run at all. Everything else is optional and purely additive — unset, each one just doesn't register its feature; nothing else changes. See `.env.example` for the full list: `TAVILY_API_KEY` (web search), `NEO4J_URI`/`NEO4J_USERNAME`/`NEO4J_PASSWORD` (GraphRAG), `ARTEMIS_API_KEYS` (auth + multi-tenancy), `ARTEMIS_RATE_LIMIT_PER_MINUTE`, `ARTEMIS_MEMORY_DB_PATH` (conversation memory), `ARTEMIS_CORS_ORIGINS`.

---

## Usage

### Run with Supervisor (v2 — recommended)

```python
from artemis.agent import run_agent_v2

result = run_agent_v2("What does the document say about onboarding?")
print(result["final_answer"])
print(f"Routed to: {result['routed_to']}")   # e.g. "rag_search"
```

### Run the API

Same config as the CLI (env vars). Start the HTTP server:

```bash
# Default port 8000; override with ARTEMIS_API_PORT
python -m artemis.api
```

Or with uvicorn directly:

```bash
uvicorn artemis.api:app --host 0.0.0.0 --port 8000
```

- **GET /health** — Returns 200 if the runtime and Qdrant are ready; 503 otherwise. Unauthenticated (standard for infra probes).
- **POST /query** — Body: `{"query": "your question", "message_history": null, "conversation_id": null}`. Pass `message_history` yourself for client-managed multi-turn, *or* pass back the `conversation_id` from a previous response to let the server remember the conversation (SQLite-backed, see `artemis/memory.py`) — once a `conversation_id` is sent, the server's stored history is authoritative and `message_history` is ignored. Returns `{"final_answer", "routed_to", "error", "tool_calls", "conversation_id", "metrics"}` (metrics: latency, tokens, cost).
- **GET /status**, **GET /collections**, **GET /collections/{name}**, **GET /eval/latest** — dashboard endpoints.

CORS is locked down by default (only `http://localhost:5173`, the Vite dev server, is allowed). To call the API from a browser-based frontend hosted elsewhere, set `ARTEMIS_CORS_ORIGINS` (comma-separated) — see `.env.example`.

**Auth & multi-tenancy** (optional, off by default): set `ARTEMIS_API_KEYS` (see `.env.example`) to require `Authorization: Bearer <key>` or `X-API-Key: <key>` on every endpoint except `/health`. Each key maps to its own tenant, fully isolated:

- **Collection management** (list/get/create/clear/delete) is namespaced to that tenant's own collections — a tenant can never list, inspect, or delete another tenant's collection, since the real Qdrant collection name differs.
- **Search and ingestion** (`search_documents`/`ingest_file`/`ingest_directory`) run against that tenant's own pair of Qdrant collections (`{tenant}__artemis_system_docs`/`{tenant}__artemis_user_docs`), built lazily on first use and cached — not the shared global ones. One embedding model is loaded once and reused across all tenants.
- `POST /query` is rate-limited per tenant (`ARTEMIS_RATE_LIMIT_PER_MINUTE`, default 30/min).

An ad-hoc `create_collection("foo")` is also immediately searchable/ingestible — `create_collection` wires a new Indexer/Retriever into the live registry on the spot, no restart needed; `delete_collection` reverses it. See `artemis/auth.py`'s module docstring for the full tenancy design.

### Run the MCP server

Exposes the same registry of tools over MCP's stdio transport, scoped per role:

```bash
# Default scope is rag_search; see artemis/mcp/scopes.py for the full list
python -m artemis.mcp --scope rag_search
python -m artemis.mcp --scope ingestion
python -m artemis.mcp --scope collection_management
python -m artemis.mcp --scope web_search  # exposes nothing until TAVILY_API_KEY is set
```

Point any MCP-compatible client (Claude Desktop, an MCP Inspector, etc.) at this command as a stdio server. Each scope only exposes the tools that scope's sub-agent uses — e.g. `rag_search` never exposes `delete_collection`.

### Run agent evals

```bash
# Safe default: skips the two cases that actually call ingest_file/ingest_directory
python scripts/eval_agent.py --dataset tests/eval/golden_dataset.json --skip-mutating

# Full suite (including mutating ingest cases) -- disposable Qdrant only, see tests/eval/README.md
python scripts/eval_agent.py --dataset tests/eval/golden_dataset.json
```

Each run prints task success rate, routing/tool-selection accuracy, step counts, and token/cost totals, then writes a timestamped JSON report to `eval_reports/` (gitignored). The dashboard's Eval card reads the latest report via `GET /eval/latest`.

### Run the GraphRAG demo

Requires a Neo4j instance (free tier at [console.neo4j.io](https://console.neo4j.io) works) — set `NEO4J_URI`/`NEO4J_USERNAME`/`NEO4J_PASSWORD` in `.env` (see `.env.example`):

```bash
python scripts/demo_graphrag.py
```

Ingests the exact multi-hop example from this project's own design-review doc (`ARTEMIS_improvements.txt`) into both an in-memory Qdrant and a disposable-tenant Neo4j graph, then runs the same question ("Which services are used by projects managed by teams reporting to Sarah?") against semantic search and graph search side by side — showing graph search actually traces the relationship chain across documents, not just asserting that it should.

### Live demo

- **Demo base URL:** `http://54.87.62.83:8000`
- **Swagger UI:** `http://54.87.62.83:8000/docs`
- **Health:** `GET /health`
- **Query:** `POST /query`

The demo is served over **HTTP** (no HTTPS). It is best-effort: the instance may be stopped or restarted, and the public IP can change without an Elastic IP, so the demo may be unavailable at times.

### Frontend

A React + Vite chat UI lives in `frontend/`. It calls `POST /query` and shows each answer's `routed_to` agent and `tool_calls` as an expandable trace — a visual demo of the Supervisor routing.

A second **Dashboard tab** polls `GET /status`, `/collections`, and `/eval/latest` to show system health, a Qdrant collection browser, and the latest eval run's metrics. It's read-only by design — mutating actions (create/delete/clear a collection) stay chat-only via the `collection_management` agent.

```bash
cd frontend
npm install
cp .env.example .env   # VITE_API_BASE_URL defaults to http://localhost:8000
npm run dev
```

Open the printed local URL (default `http://localhost:5173`). Point `VITE_API_BASE_URL` at the live demo (`http://54.87.62.83:8000`) instead of localhost to try it against the hosted backend.

The backend's CORS allow-list includes `http://localhost:5173` by default, so no server-side config is needed for local dev. To deploy the frontend (e.g. to Vercel): set the project's root directory to `frontend`, set `VITE_API_BASE_URL` to your backend's URL, and after the first deploy add the resulting `https://*.vercel.app` URL to the backend's `ARTEMIS_CORS_ORIGINS` env var (see `.env.example`) so the browser is allowed to call it.

Note: the live demo backend is HTTP-only while a Vercel deployment is HTTPS — browsers may block this as mixed content. This is a known limitation of the current demo setup, not a frontend bug.

### Run with Docker

The non-Docker way (install with pip, run `python -m artemis.api` or `python -m artemis.agent.run --v2`) is unchanged and remains the default for local development. To run in a container:

```bash
# Build
docker build -t artemis .

# Run the API (provide .env or -e for GROQ_API_KEY, QDRANT_URL, QDRANT_API_KEY)
docker run --env-file .env -p 8000:8000 artemis

# Run the CLI (one-off query)
docker run --env-file .env -it artemis python -m artemis.agent.run --v2 "Your query"
```

With docker-compose (API only; optional local Qdrant via `--profile with-qdrant`):

```bash
docker-compose up --build
```

See [docs/DEPLOY_AWS_FREE.md](docs/DEPLOY_AWS_FREE.md) for deployment options.

### Postman (collection + environments)

Import the Postman assets in `postman/`:
- **Collection:** `postman/ARTEMIS_API.postman_collection.json`
- **Local env:** `postman/ARTEMIS.postman_environment.json`
- **Demo env:** `postman/ARTEMIS_DEMO.postman_environment.json`

See `postman/README.md` for import steps.

Optional: hosted Postman docs (may change over time): [Postman workspace request docs](https://planetary-desert-315596.postman.co/workspace/My-Workspace~070a057c-0089-4b38-8434-707e445eb7b7/request/32894704-e64db534-5b65-4245-81f8-4624e7326966?action=share&creator=32894704&ctx=documentation&active-environment=32894704-b4ddc88a-8114-40eb-81f0-0ddee0104976)

### Run with legacy agent (v1)

```python
from artemis.agent import run_agent

result = run_agent("What does the document say about onboarding?")
print(result["final_answer"])
```

### Ingest documents

```python
from artemis.rag import Indexer, FileType, ingest_file, DocumentSchema

indexer = Indexer(collection_name="artemis_user_docs")
ingest_file("manual.pdf", FileType.PDF, indexer)
ingest_file("restaurants.csv", FileType.CSV, indexer, schema=DocumentSchema.RESTAURANT)
```

### Search directly

```python
from artemis.rag import Retriever, RetrievalMode, Indexer

indexer = Indexer(collection_name="artemis_user_docs")
retriever = Retriever(mode=RetrievalMode.SEMANTIC, indexer=indexer)
results = retriever.retrieve("Italian restaurants in Mumbai", k=5)
```

---

## Architecture

### Supervisor flow (v2)

```
run_agent_v2(query)
    │
    ├─ build ToolRegistry (all RAG tools)
    ├─ load SystemContext (live Qdrant metadata)
    │
    └─ Supervisor.invoke(query)
            │
            ├─ _route(): single LLM call → JSON {"agent": "rag_search"}
            │
            └─ agents[agent_name].invoke(query)
                    │
                    └─ SubAgentGraph (filtered registry + focused prompt)
                            │
                            planner ──► tool_node ──► planner ──► ...
                                                              └──► direct_answer
```

---

## Project structure

```
artemis/
├── agent/
│   ├── supervisor.py          # Supervisor: classify + dispatch
│   ├── context.py             # SystemContext + load_system_context()
│   ├── agents/
│   │   ├── base.py            # SubAgentGraph + _filter_registry()
│   │   ├── rag_agent.py       # build_rag_agent()
│   │   ├── ingestion_agent.py # build_ingestion_agent()
│   │   ├── collection_agent.py# build_collection_agent()
│   │   └── web_search_agent.py# build_web_search_agent()
│   ├── graph.py               # AgentGraph (v1, legacy) -- not related to artemis/graph/ (GraphRAG)
│   ├── run.py                 # run_agent(), run_agent_v2(), CLI
│   └── prompts/                # Per-agent prompt classes
├── graph/                      # GraphRAG: client.py, extraction.py, store.py, search.py (optional, NEO4J_* env vars)
├── auth.py                     # API-key auth, per-tenant isolation, rate limiting
├── memory.py                   # Server-side conversation memory (SQLite)
├── mcp/                        # MCP server: scopes.py, adapter.py, server.py (python -m artemis.mcp)
├── eval/                       # Eval harness: dataset.py, runner.py, metrics.py, report.py, retrieval_metrics.py
└── rag/
    ├── core/                  # Indexer, Retriever, Embedder
    └── ingestion/
        ├── chunkers/          # fixed, semantic, agentic, csv_row...
        ├── loaders/           # PDF, DOCX, MD, CSV loaders
        └── converters/        # CSV schema converters

scripts/eval_agent.py              # Agent eval CLI entrypoint
scripts/benchmark_retrieval.py     # Retrieval-quality benchmark (Recall@K, MRR)
scripts/demo_graphrag.py           # GraphRAG multi-hop demo (needs NEO4J_* env vars)
tests/eval/golden_dataset.json     # 16-case golden dataset for the agent eval harness
tests/eval/retrieval_dataset.json  # 18-query labeled dataset for the retrieval benchmark
```

---

## Roadmap

- Integration tests for Supervisor + sub-agents
- Structure-aware chunking strategy (see #4)
- Summarized/long-term memory (current memory is full raw transcript, capped only by what each prompt truncates to; no cross-conversation recall)
- GraphRAG: an agentic retrieval planner that chooses vector/graph/hybrid per query and evaluates evidence sufficiency before answering, rather than the agent picking search_mode once per call (see `ARTEMIS_improvements.txt`'s original multi-phase GraphRAG proposal for the full design)
- GraphRAG: entity resolution beyond exact name match (e.g. "Director Sarah" vs "Sarah Chen" currently extract as distinct entities), and provenance as graph nodes (Document/Chunk) rather than string properties
- GraphRAG: wire ad-hoc tenant-created collections into graph extraction too (same limitation noted for search_documents/ingest_file above)

---

## Contributing

Contributions are welcome. Check the open issues — there are several good first issue entries that don't require deep codebase knowledge.

```bash
git clone https://github.com/Anshumanv28/A.R.T.E.M.I.S.git
cd A.R.T.E.M.I.S
pip install -e .
pytest tests/
```

See CONTRIBUTING.md once it's added (tracked in #2).

---

## Tech stack

| Layer | Tool |
|-------|------|
| Agent orchestration | LangGraph |
| LLM providers | Groq · OpenAI |
| Vector database | Qdrant |
| Graph database | Neo4j (AuraDB free tier or self-hosted) — optional, GraphRAG |
| Embeddings | Sentence Transformers |
| Keyword search | BM25 (`rank-bm25`) |
| Reranking | Cross-encoder (`sentence-transformers`) |
| Web search | Tavily — optional, `web_search` sub-agent |
| Conversation memory | SQLite (`artemis/memory.py`) |
| HTTP API | FastAPI |
| Tool protocol | MCP (Model Context Protocol) |
| Agent evaluation | Custom golden-dataset harness (`artemis/eval/`) + retrieval benchmark (`scripts/benchmark_retrieval.py`) |
| Code style | Black |

---

## License

MIT — see [LICENSE](LICENSE).

---

**Made with 🏹 by [Anshuman](https://github.com/Anshumanv28)**
