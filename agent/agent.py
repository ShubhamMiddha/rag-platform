"""
agent/agent.py – RAG Platform LangGraph Agent
==============================================
A 3-node LangGraph graph:

    [embed_query] → [retrieve] → [generate] → END

Node responsibilities:
  embed_query  – convert the user question into a 1536-dim vector
  retrieve     – cosine similarity search against pgvector
  generate     – build prompt with context, call gpt-4o-mini, stream answer

Two interfaces:
  CLI  → python3 agent/agent.py "your question here"
  HTTP → python3 agent/agent.py --serve   (FastAPI on port 8000)

Java/Kafka analogy:
  The graph is like a Kafka Streams topology:
    - State   = the stream record being enriched at each stage
    - Nodes   = stream processors that transform the record
    - Edges   = the topic channels between processors
"""

import os
import sys
import time
import logging
import argparse
from typing import TypedDict, List, Optional, Any

# ── Load .env ─────────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

# ── Third-party ───────────────────────────────────────────────────────
import psycopg2
import psycopg2.extras
from openai import OpenAI

from langgraph.graph import StateGraph, END

# ── Observability ─────────────────────────────────────────────────────
from observability.metrics import (
    inc_query,
    observe_query_latency,
    observe_chunks_retrieved,
    observe_similarity_score,
    track_retrieval,
    track_llm,
    track_query_embedding,
)
from observability.kafka_producer import emit_event
from governance.prompt_store import get_active_prompt, seed_defaults
from governance.input_filter import check_input

# ── Logging ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Silence noisy http logs in CLI mode ──────────────────────────────
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


# ══════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════

DATABASE_URL      = os.environ["DATABASE_URL"]
OPENAI_API_KEY    = os.environ["OPENAI_API_KEY"]

EMBEDDING_MODEL   = "text-embedding-3-small"
LLM_MODEL         = "gpt-4o-mini"
TOP_K             = 5       # number of chunks to retrieve per query
MIN_SIMILARITY    = 0.2     # discard chunks below this cosine similarity score

_openai = OpenAI(api_key=OPENAI_API_KEY)


# ══════════════════════════════════════════════════════════════════════
#  GRAPH STATE
#  TypedDict = Python's way of defining a typed dictionary.
#  Think of it as a Java record / POJO — just a container for typed fields.
#  LangGraph passes this state object between every node in the graph,
#  each node reads what it needs and writes its outputs back into it.
# ══════════════════════════════════════════════════════════════════════

class RAGState(TypedDict):
    # ── Inputs ──────────────────────────────────────────────────────
    query: str                          # the user's question

    # ── Intermediate ────────────────────────────────────────────────
    query_embedding: Optional[List[float]]   # 1536-dim vector of the query
    retrieved_chunks: Optional[List[dict]]   # list of {content, source, similarity}

    # ── Output ──────────────────────────────────────────────────────
    answer: Optional[str]               # final generated answer
    sources: Optional[List[str]]        # source files used in the answer

    # ── Metadata ────────────────────────────────────────────────────
    retrieval_latency_ms: Optional[float]
    llm_latency_ms: Optional[float]
    total_latency_ms: Optional[float]


# ══════════════════════════════════════════════════════════════════════
#  NODE 1 – EMBED QUERY
#  Converts the user's text question into a vector.
#  Same embedding model used during ingestion — critical for retrieval
#  to work correctly. Using different models = comparing apples to oranges.
# ══════════════════════════════════════════════════════════════════════

def embed_query(state: RAGState) -> dict:
    """Embed the user query using the same model used during ingestion."""
    log.info(f"  [embed_query] Embedding query: '{state['query'][:80]}'")

    # ── ✦ METRICS: time the query embedding call ──────────────────────
    with track_query_embedding():
        response = _openai.embeddings.create(
            model=EMBEDDING_MODEL,
            input=state["query"],
        )

    embedding = response.data[0].embedding
    log.info(f"  [embed_query] ✓ Got {len(embedding)}-dim vector")
    return {"query_embedding": embedding}


# ══════════════════════════════════════════════════════════════════════
#  NODE 2 – RETRIEVE
#  Runs cosine similarity search against pgvector.
#  The <=> operator is pgvector's cosine distance operator.
#  Distance = 1 - similarity, so ORDER BY distance ASC = most similar first.
#
#  Java analogy: this is like a JPA repository findTopKBySimilarity()
#  backed by an HNSW index instead of a B-tree.
# ══════════════════════════════════════════════════════════════════════

def retrieve(state: RAGState) -> dict:
    """Search pgvector for the top-K most similar chunks."""
    t_start = time.time()

    embedding = state["query_embedding"]

    # Format the vector as pgvector expects: '[x,y,z,...]'
    vec_str = "[" + ",".join(str(x) for x in embedding) + "]"

    conn = psycopg2.connect(DATABASE_URL)

    # ── ✦ METRICS: time the DB similarity search ──────────────────────
    with track_retrieval():
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT
                        content,
                        source,
                        chunk_index,
                        metadata,
                        1 - (embedding <=> %s::vector) AS similarity
                    FROM documents
                    WHERE 1 - (embedding <=> %s::vector) >= %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vec_str, vec_str, MIN_SIMILARITY, vec_str, TOP_K)
                )
                rows = cur.fetchall()
        finally:
            conn.close()

    retrieval_ms = (time.time() - t_start) * 1000
    chunks = [dict(row) for row in rows]

    # ── ✦ METRICS: record chunk count and per-chunk similarity scores ──
    observe_chunks_retrieved(len(chunks))
    for c in chunks:
        observe_similarity_score(float(c["similarity"]))

    log.info(f"  [retrieve] ✓ Found {len(chunks)} chunks "
             f"in {retrieval_ms:.0f}ms "
             f"(min_similarity={MIN_SIMILARITY})")

    for i, c in enumerate(chunks):
        log.info(f"    [{i+1}] similarity={c['similarity']:.3f}  "
                 f"source={os.path.basename(c['source'])}  "
                 f"preview='{c['content'][:60].strip()}...'")

    return {
        "retrieved_chunks": chunks,
        "retrieval_latency_ms": round(retrieval_ms, 2),
    }


# ══════════════════════════════════════════════════════════════════════
#  NODE 3 – GENERATE
#  Builds a prompt with the retrieved context and calls gpt-4o-mini.
#  The system prompt instructs the model to stay grounded in the
#  retrieved context and admit when it doesn't know.
# ══════════════════════════════════════════════════════════════════════

# ── Seed default prompts into DB on startup (idempotent) ─────────────
seed_defaults()

# ── System prompt — loaded from DB, falls back to hardcoded if DB empty ──
# To update the prompt without restarting:
#   python3 governance/prompt_store.py save rag_system_prompt new_prompt.txt --activate
_SYSTEM_PROMPT_FALLBACK = """You are a precise technical assistant for an ML platform engineering team.

Your job is to answer questions using ONLY the context provided below.
Rules:
- If the answer is in the context, answer clearly and completely.
- If the context is partially relevant, use what you have and say what is missing.
- If the context contains no relevant information, say exactly:
  "I couldn't find relevant information in the knowledge base for this question."
- Never fabricate facts, numbers, or technical details not present in the context.
- Always cite which source document(s) your answer comes from.
- Be concise but complete. Use bullet points for lists of items."""

SYSTEM_PROMPT = get_active_prompt("rag_system_prompt", fallback=_SYSTEM_PROMPT_FALLBACK)

def generate(state: RAGState) -> dict:
    """Build prompt from retrieved context and call gpt-4o-mini."""
    t_start = time.time()

    chunks = state["retrieved_chunks"]
    query  = state["query"]

    # ── Build context block ───────────────────────────────────────
    if not chunks:
        context_block = "No relevant context was found in the knowledge base."
    else:
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source_name = os.path.basename(chunk["source"])
            context_parts.append(
                f"[Source {i}: {source_name} (similarity: {chunk['similarity']:.2f})]\n"
                f"{chunk['content'].strip()}"
            )
        context_block = "\n\n---\n\n".join(context_parts)

    # ── Collect unique sources ────────────────────────────────────
    sources = list(dict.fromkeys(
        os.path.basename(c["source"]) for c in chunks
    ))

    # ── Call LLM ─────────────────────────────────────────────────
    log.info(f"  [generate] Calling {LLM_MODEL} with "
             f"{len(chunks)} context chunks...")

    # ── ✦ METRICS: time the LLM call ─────────────────────────────────
    with track_llm():
        response = _openai.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": (
                    f"Context:\n{context_block}\n\n"
                    f"Question: {query}"
                )},
            ],
            temperature=0.1,    # low temperature = factual, deterministic answers
            max_tokens=1024,
        )

    answer = response.choices[0].message.content
    llm_ms = (time.time() - t_start) * 1000

    log.info(f"  [generate] ✓ Answer generated in {llm_ms:.0f}ms "
             f"({response.usage.total_tokens} tokens used)")

    return {
        "answer":          answer,
        "sources":         sources,
        "llm_latency_ms":  round(llm_ms, 2),
    }


# ══════════════════════════════════════════════════════════════════════
#  BUILD THE LANGGRAPH
#  StateGraph takes our RAGState TypedDict as the schema.
#  add_node() registers each function as a node.
#  add_edge() wires the execution order.
#  set_entry_point() defines where execution starts.
#  compile() validates the graph and returns a runnable.
#
#  Graph topology:
#    embed_query → retrieve → generate → END
# ══════════════════════════════════════════════════════════════════════

def build_graph():
    graph = StateGraph(RAGState)

    # Register nodes
    graph.add_node("embed_query", embed_query)
    graph.add_node("retrieve",    retrieve)
    graph.add_node("generate",    generate)

    # Wire edges
    graph.set_entry_point("embed_query")
    graph.add_edge("embed_query", "retrieve")
    graph.add_edge("retrieve",    "generate")
    graph.add_edge("generate",    END)

    return graph.compile()


# Compile once at module load — reused by both CLI and HTTP server
rag_graph = build_graph()
log.info("RAG graph compiled — nodes: embed_query → retrieve → generate → END")


# ══════════════════════════════════════════════════════════════════════
#  QUERY RUNNER
#  Wraps graph.invoke() with timing, logging, and Kafka emission.
#  Both CLI and HTTP interfaces call this.
# ══════════════════════════════════════════════════════════════════════

def run_query(query: str) -> dict:
    """
    Execute the full RAG pipeline for a given query.
    Returns a dict with answer, sources, and latency breakdown.
    """
    log.info(f"")
    log.info(f"{'─'*60}")
    log.info(f"  Query: {query}")
    log.info(f"{'─'*60}")
    t_total = time.time()

    # ── ✦ INPUT FILTER: run all 3 levels before touching the RAG pipeline ──
    filter_result = check_input(query)
    if not filter_result.passed:
        # Emit a rejection event to Kafka for monitoring
        emit_event("input.rejected", {
            "query":        query,
            "level":        filter_result.level,
            "reason":       filter_result.reason,
            "details":      filter_result.details,
        })
        # Count as a query so dashboards reflect total traffic including blocked
        inc_query("blocked")
        log.info("  🚫 Query blocked at Level %d (%s)",
                 filter_result.level, filter_result.reason)
        return {
            "query":                query,
            "answer":               filter_result.user_message,
            "sources":              [],
            "retrieved_chunks":     [],
            "blocked":              True,
            "block_reason":         filter_result.reason,
            "retrieval_latency_ms": 0,
            "llm_latency_ms":       0,
            "total_latency_ms":     round((time.time() - t_total) * 1000, 2),
        }

    # Invoke the graph — LangGraph runs all nodes in order
    # and merges state updates automatically
    try:
        result = rag_graph.invoke({
            "query":            query,
            "query_embedding":  None,
            "retrieved_chunks": None,
            "answer":           None,
            "sources":          None,
            "retrieval_latency_ms": None,
            "llm_latency_ms":       None,
            "total_latency_ms":     None,
        })

        total_ms = round((time.time() - t_total) * 1000, 2)
        result["total_latency_ms"] = total_ms

        # ── ✦ METRICS: end-to-end query latency + status ──────────────
        observe_query_latency(total_ms / 1000)
        chunks = result.get("retrieved_chunks") or []
        status = "no_results" if not chunks else "success"
        inc_query(status)

        log.info(f"")
        log.info(f"  ✅  Total latency: {total_ms}ms  "
                 f"(retrieval={result.get('retrieval_latency_ms')}ms  "
                 f"llm={result.get('llm_latency_ms')}ms)")

        # Emit observability event to Kafka (non-blocking, best-effort)
        emit_event("query.completed", {
            "query":                query,
            "chunks_retrieved":     len(chunks),
            "sources":              result.get("sources", []),
            "retrieval_latency_ms": result.get("retrieval_latency_ms"),
            "llm_latency_ms":       result.get("llm_latency_ms"),
            "total_latency_ms":     total_ms,
        })

        return result

    except Exception as e:
        # ── ✦ METRICS: count errors ───────────────────────────────────
        inc_query("error")
        log.error(f"  ❌  Query failed: {e}", exc_info=True)
        raise


# ══════════════════════════════════════════════════════════════════════
#  INTERFACE 1 – CLI
#  Usage:
#    python3 agent/agent.py "What is HNSW and why is it used?"
#    python3 agent/agent.py   (interactive mode — type questions in a loop)
# ══════════════════════════════════════════════════════════════════════

def run_cli(query: Optional[str] = None):
    if query:
        # Single query mode
        result = run_query(query)
        print("\n" + "═"*60)
        print("  ANSWER")
        print("═"*60)
        print(result["answer"])
        print()
        if result.get("sources"):
            print(f"  Sources: {', '.join(result['sources'])}")
        print(f"  Latency: {result['total_latency_ms']}ms")
        print("═"*60 + "\n")
    else:
        # Interactive loop mode
        print("\n" + "═"*60)
        print("  RAG Platform – Interactive Query Mode")
        print("  Type your question and press Enter.")
        print("  Type 'exit' or Ctrl+C to quit.")
        print("═"*60 + "\n")
        while True:
            try:
                query = input("  Question: ").strip()
                if not query:
                    continue
                if query.lower() in ("exit", "quit", "q"):
                    print("  Goodbye!")
                    break
                result = run_query(query)
                print("\n" + "─"*60)
                print(result["answer"])
                if result.get("sources"):
                    print(f"\n  Sources: {', '.join(result['sources'])}")
                print(f"  Latency: {result['total_latency_ms']}ms")
                print("─"*60 + "\n")
            except KeyboardInterrupt:
                print("\n  Goodbye!")
                break


# ══════════════════════════════════════════════════════════════════════
#  INTERFACE 2 – HTTP API (FastAPI)
#  Usage:
#    python3 agent/agent.py --serve
#    curl -X POST http://localhost:8000/query \
#         -H "Content-Type: application/json" \
#         -d '{"query": "What is HNSW?"}'
#
#  Endpoints:
#    POST /query      – run a RAG query
#    GET  /health     – liveness check
#    GET  /docs       – auto-generated Swagger UI (FastAPI built-in)
# ══════════════════════════════════════════════════════════════════════

def run_server(host: str = "0.0.0.0", port: int = 8000):
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel
        import uvicorn
    except ImportError:
        print("FastAPI not installed. Run: pip3 install fastapi uvicorn")
        sys.exit(1)

    app = FastAPI(
        title="RAG Platform API",
        description="LangGraph-powered Retrieval Augmented Generation",
        version="1.0.0",
    )

    # Allow all origins for local development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request / Response models ─────────────────────────────────
    class QueryRequest(BaseModel):
        query: str
        top_k: Optional[int] = None     # override default TOP_K if provided

    class ChunkInfo(BaseModel):
        source: str
        similarity: float
        preview: str

    class QueryResponse(BaseModel):
        query: str
        answer: str
        sources: List[str]
        chunks_retrieved: int
        retrieval_latency_ms: float
        llm_latency_ms: float
        total_latency_ms: float

    # ── Endpoints ─────────────────────────────────────────────────

    @app.get("/health")
    def health():
        """
        Liveness check — is the process alive?
        Fast: no DB or network calls. Used by Docker/k8s to decide
        whether to restart the container. Always returns 200 if the
        process is running.
        """
        return {
            "status": "ok",
            "model":  LLM_MODEL,
            "graph":  "embed_query→retrieve→generate",
        }

    @app.get("/health/ready")
    def health_ready():
        """
        Readiness check — are all dependencies reachable?
        Checks: Postgres + pgvector, Kafka, Pushgateway, prompt store.
        Returns 200 if all healthy, 503 if any component is degraded.
        Used by load balancers to decide whether to route traffic here.

        Response shape:
        {
            "status": "healthy" | "degraded",
            "components": {
                "postgres":     {"status": "ok",      "detail": "24 chunks"},
                "kafka":        {"status": "ok",      "detail": ""},
                "pushgateway":  {"status": "degraded","detail": "...error..."},
                "prompt_store": {"status": "ok",      "detail": "v1 active"},
            }
        }
        """
        import time as _time
        import requests as _requests
        from fastapi import Response as _Response

        components = {}
        overall_healthy = True

        # ── Postgres + pgvector ──────────────────────────────────────
        try:
            t0 = _time.perf_counter()
            conn = psycopg2.connect(DATABASE_URL)
            with conn.cursor() as cur:
                # Verify pgvector extension is loaded
                cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                ext = cur.fetchone()
                if not ext:
                    raise RuntimeError("pgvector extension not installed")
                # Count ingested chunks as a meaningful liveness signal
                cur.execute("SELECT COUNT(*) FROM documents")
                chunk_count = cur.fetchone()[0]
            conn.close()
            latency_ms = round((_time.perf_counter() - t0) * 1000, 1)
            components["postgres"] = {
                "status": "ok",
                "detail": f"{chunk_count} chunks ingested",
                "latency_ms": latency_ms,
            }
        except Exception as e:
            components["postgres"] = {"status": "degraded", "detail": str(e)}
            overall_healthy = False

        # ── Kafka ────────────────────────────────────────────────────
        try:
            from kafka import KafkaAdminClient
            admin = KafkaAdminClient(
                bootstrap_servers=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
                request_timeout_ms=3000,
            )
            topics = admin.list_topics()
            admin.close()
            obs_topic = os.environ.get("KAFKA_TOPIC_OBSERVABILITY", "rag.observability.events")
            detail = f"topic '{obs_topic}' exists" if obs_topic in topics else f"topic '{obs_topic}' not yet created"
            components["kafka"] = {"status": "ok", "detail": detail}
        except Exception as e:
            components["kafka"] = {"status": "degraded", "detail": str(e)}
            overall_healthy = False

        # ── Pushgateway ──────────────────────────────────────────────
        try:
            pushgateway_url = os.environ.get("PUSHGATEWAY_URL", "localhost:9091")
            resp = _requests.get(f"http://{pushgateway_url}/-/healthy", timeout=3)
            if resp.status_code == 200:
                components["pushgateway"] = {"status": "ok", "detail": ""}
            else:
                raise RuntimeError(f"HTTP {resp.status_code}")
        except Exception as e:
            # Pushgateway is non-critical — mark degraded but don't fail overall
            components["pushgateway"] = {"status": "degraded", "detail": str(e)}

        # ── Prompt store ─────────────────────────────────────────────
        try:
            from governance.prompt_store import _store
            prompt = _store.get_active("rag_system_prompt")
            if prompt:
                components["prompt_store"] = {
                    "status": "ok",
                    "detail": f"active prompt loaded ({len(prompt)} chars)",
                }
            else:
                components["prompt_store"] = {
                    "status": "degraded",
                    "detail": "no active prompt found",
                }
                overall_healthy = False
        except Exception as e:
            components["prompt_store"] = {"status": "degraded", "detail": str(e)}
            overall_healthy = False

        # ── Build response ───────────────────────────────────────────
        status_code = 200 if overall_healthy else 503
        body = {
            "status":     "healthy" if overall_healthy else "degraded",
            "components": components,
        }

        from fastapi.responses import JSONResponse
        return JSONResponse(content=body, status_code=status_code)

    @app.get("/metrics")
    def metrics():
        # ── ✦ METRICS: expose Prometheus metrics on the same port as FastAPI ──
        # Prometheus scrapes http://host.docker.internal:8000/metrics
        # (configured in infra/prometheus/prometheus.yml)
        from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
        from fastapi import Response
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/query", response_model=QueryResponse)
    def query_endpoint(request: QueryRequest):
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        try:
            result = run_query(request.query)
        except Exception as e:
            log.error(f"Query failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

        return QueryResponse(
            query=request.query,
            answer=result["answer"],
            sources=result.get("sources") or [],
            chunks_retrieved=len(result.get("retrieved_chunks") or []),
            retrieval_latency_ms=result.get("retrieval_latency_ms") or 0,
            llm_latency_ms=result.get("llm_latency_ms") or 0,
            total_latency_ms=result.get("total_latency_ms") or 0,
        )

    log.info(f"Starting RAG API server on http://{host}:{port}")
    log.info(f"Swagger UI:       http://localhost:{port}/docs")
    log.info(f"Liveness:         http://localhost:{port}/health")
    log.info(f"Readiness:        http://localhost:{port}/health/ready")
    log.info(f"Prometheus:       http://localhost:{port}/metrics")
    uvicorn.run(app, host=host, port=port, log_level="warning")


# ══════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="RAG Platform Agent – query your knowledge base"
    )
    parser.add_argument(
        "query", nargs="?", default=None,
        help="Question to ask (omit for interactive mode)"
    )
    parser.add_argument(
        "--serve", action="store_true",
        help="Start HTTP API server instead of CLI"
    )
    parser.add_argument(
        "--host", default="0.0.0.0",
        help="Host for HTTP server (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help="Port for HTTP server (default: 8000)"
    )
    args = parser.parse_args()

    if args.serve:
        run_server(host=args.host, port=args.port)
    else:
        run_cli(query=args.query)


if __name__ == "__main__":
    main()