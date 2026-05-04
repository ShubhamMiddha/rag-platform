# RAG Platform

A production-grade **Retrieval Augmented Generation (RAG)** platform built with LangGraph, pgvector, Kafka, Prometheus, and Grafana. Ingests documents, answers questions grounded in your knowledge base, and ships with full observability, prompt versioning, and input guardrails.

Built as a portfolio project demonstrating AI/ML platform engineering skills on top of a strong Java/Kafka/Spark backend foundation.

---

## Architecture

```
                        ┌─────────────────────────────────┐
                        │         RAG Agent (FastAPI)      │
                        │                                  │
  User Query ──────────►│  [Input Filter]                  │
                        │       ↓                          │
                        │  [embed_query] ──► OpenAI        │
                        │       ↓                          │
                        │  [retrieve]    ──► pgvector      │
                        │       ↓                          │
                        │  [generate]    ──► OpenAI        │
                        │       ↓                          │
  Answer ◄──────────────│  [Response]                      │
                        └──────────────┬──────────────────┘
                                       │ events
                              ┌────────▼────────┐
                              │      Kafka       │
                              └────────┬────────┘
                                       │
                    ┌──────────────────┼──────────────────┐
                    │                  │                   │
           ┌────────▼───────┐ ┌───────▼──────┐ ┌────────▼───────┐
           │   Prometheus   │ │  Pushgateway  │ │    Grafana     │
           │  (scrapes app) │ │ (ingest jobs) │ │  (dashboard)   │
           └────────────────┘ └──────────────┘ └────────────────┘

  Postgres 16 + pgvector ── vector similarity search (HNSW index)
  prompt_versions table  ── prompt versioning + live reload
```

---

## Features

**Document Ingestion**
- Supports PDF, plain text, markdown, and web URLs
- Fixed-size chunking at 500 tokens with 150-token overlap (prevents boundary gaps)
- OpenAI `text-embedding-3-small` embeddings (1536 dimensions)
- Content-hash deduplication — safe to re-run on the same documents
- HNSW index (`m=16`, `ef_construction=64`) for sub-100ms similarity search

**RAG Agent**
- 3-node LangGraph graph: `embed_query → retrieve → generate`
- Cosine similarity retrieval with configurable `TOP_K` and `MIN_SIMILARITY` threshold
- CLI mode and FastAPI HTTP interface
- Prompt loaded from versioned DB store — no redeploy needed to update behaviour

**Input Filtering & Guardrails**
- Level 1: Rule-based — length, gibberish, prompt injection pattern detection
- Level 2: Relevance — embedding similarity check against knowledge base
- Level 3: Safety — gpt-4o-mini classification (toggleable via env var)
- All rejections emitted to Kafka as `input.rejected` events

**Observability**
- 12 Prometheus metrics covering ingestion + query path (counters + histograms)
- Kafka events for every ingestion, query, and rejection with structured envelopes
- Prometheus Pushgateway for batch job (ingest) metrics
- Grafana dashboard: p50/p95/p99 latency, query rate by status, similarity distribution, ingestion health

**Governance**
- `prompt_store.py` — full prompt versioning in Postgres
- Save, activate, rollback to any version with one CLI command
- 60s in-process cache so live prompt changes propagate without restart
- CLI: `python3 governance/prompt_store.py list|show|save|activate`

**Health Checks**
- `GET /health` — liveness (instant, no DB calls)
- `GET /health/ready` — readiness (checks Postgres, Kafka, Pushgateway, prompt store)
- Returns per-component status + HTTP 503 if any critical dependency is degraded

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM + Embeddings | OpenAI gpt-4o-mini, text-embedding-3-small |
| Agent framework | LangGraph |
| Vector store | Postgres 16 + pgvector (HNSW index) |
| API | FastAPI + uvicorn |
| Streaming platform | Apache Kafka (Confluent) |
| Metrics | Prometheus + Pushgateway |
| Dashboards | Grafana |
| Infrastructure | Docker Compose (7 services) |
| Language | Python 3.11 |

---

## Project Structure

```
rag-platform/
├── agent/
│   ├── agent.py           # LangGraph RAG agent — CLI + FastAPI
│   └── test_agent.py      # 23-test suite (categories A/B/C)
├── ingestion/
│   └── ingest.py          # Document ingestion pipeline
├── governance/
│   ├── prompt_store.py    # Prompt versioning backed by Postgres
│   └── input_filter.py    # Three-level input filtering + guardrails
├── observability/
│   ├── metrics.py         # Prometheus metrics (12 metrics)
│   └── kafka_producer.py  # Singleton Kafka event producer
├── infra/
│   ├── postgres/
│   │   └── init.sql       # Schema: documents, prompt_versions, observability_events
│   ├── prometheus/
│   │   └── prometheus.yml # Scrape config: rag-app + pushgateway
│   └── grafana/
│       └── provisioning/  # Auto-provisioned datasource + dashboard
├── docker-compose.yml     # 7 services: postgres, zookeeper, kafka, kafka-ui,
│                          #             pushgateway, prometheus, grafana
└── .env                   # Credentials and config (never commit)
```

---

## Quick Start

**Prerequisites:** Docker Desktop, Python 3.11, an OpenAI API key.

```bash
# 1. Clone and configure
git clone https://github.com/YOUR_USERNAME/rag-platform.git
cd rag-platform
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 2. Start infrastructure (7 Docker services)
docker compose up -d
docker compose ps   # wait for all services to show healthy

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Set Python path and seed the prompt store
export PYTHONPATH=$(pwd)
python3 governance/prompt_store.py seed

# 5. Ingest documents
python3 ingestion/ingest.py --source ./docs/

# 6. Start the agent
python3 agent/agent.py --serve

# 7. Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is a feature store?"}'
```

---

## Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/query` | Run a RAG query |
| `GET` | `/health` | Liveness check |
| `GET` | `/health/ready` | Readiness check (all dependencies) |
| `GET` | `/metrics` | Prometheus metrics scrape |
| `GET` | `/docs` | Swagger UI |

---

## Observability

| Tool | URL | What you see |
|---|---|---|
| Grafana | http://localhost:3000 | p99 latency, query rate, similarity distribution, ingestion health |
| Prometheus | http://localhost:9090 | Raw metrics + target status |
| Kafka UI | http://localhost:8080 | Observability events per query and ingestion |
| Pushgateway | http://localhost:9091 | Ingestion batch job metrics |

---

## Prompt Management

```bash
# List all versions
python3 governance/prompt_store.py list rag_system_prompt

# Save a new version from a file
python3 governance/prompt_store.py save rag_system_prompt new_prompt.txt --activate

# Rollback to version 1
python3 governance/prompt_store.py activate rag_system_prompt 1

# Show current active prompt
python3 governance/prompt_store.py show rag_system_prompt
```

---

## Test Suite

```bash
python3 agent/test_agent.py           # all 23 tests
python3 agent/test_agent.py --category A   # must-pass retrieval tests
python3 agent/test_agent.py --category B   # graceful failure tests
python3 agent/test_agent.py --category C   # quality / regression tests
```

---

## Key Engineering Decisions

**Why pgvector instead of Pinecone?**
Postgres already handles persistence, transactions, and backups. Adding a dedicated vector DB introduces a new service, SDK, and operational burden. pgvector with HNSW indexing handles millions of vectors at sub-100ms latency — more than sufficient for this scale.

**Why LangGraph instead of a plain function chain?**
LangGraph makes the execution graph explicit and inspectable. Each node has a clear contract (input state → output state). Adding a new step (reranking, caching, query rewriting) means adding a node and an edge — not refactoring a chain of nested function calls.

**Why Prometheus Pushgateway for ingestion?**
The ingestion pipeline is a short-lived CLI process. A standard Prometheus `/metrics` endpoint would die with the process before Prometheus gets to scrape it. The Pushgateway persists metrics from batch jobs between scrapes — the standard Prometheus-recommended pattern for this case.

**Why separate liveness and readiness endpoints?**
`/health` answers "is the process alive?" — Docker uses this to decide whether to restart. `/health/ready` answers "are all dependencies reachable?" — a load balancer uses this to decide whether to route traffic. Conflating the two means a transient DB blip causes unnecessary container restarts.

---

## What This Project Demonstrates

- **AI/ML platform engineering**: end-to-end RAG pipeline with production-grade observability
- **Distributed systems**: Kafka event streaming, Prometheus metrics, multi-service Docker orchestration
- **Data engineering patterns**: vector embeddings, HNSW indexing, chunking strategies, deduplication
- **Backend engineering**: FastAPI, LangGraph, psycopg2, singleton patterns, graceful degradation
- **Operational maturity**: health checks, prompt versioning, input guardrails, Grafana dashboards
