"""
observability/metrics.py
Prometheus metrics for the RAG platform.

Covers two instrumentation surfaces:
  - Ingestion  (ingest.py)   : doc_ingested_total, chunk_ingested_total,
                                ingestion_latency_seconds, embedding_latency_seconds,
                                dedup_skipped_total
  - Query/Agent (agent.py)   : query_total, query_latency_seconds,
                                retrieval_latency_seconds, llm_latency_seconds,
                                chunks_retrieved, similarity_score

Usage
-----
# In ingest.py
from observability.metrics import (
    inc_doc_ingested, inc_chunk_ingested, inc_dedup_skipped,
    observe_ingestion_latency, observe_embedding_latency,
)

# In agent.py
from observability.metrics import (
    inc_query, observe_query_latency,
    observe_retrieval_latency, observe_llm_latency,
    observe_chunks_retrieved, observe_similarity_score,
)

# FastAPI / standalone: call start_metrics_server() once at startup.
# Inside Docker the /metrics endpoint is scraped by prometheus on port 8001.
"""

from __future__ import annotations

import os
import time
import logging
from contextlib import contextmanager
from typing import Generator

from prometheus_client import (
    Counter,
    Histogram,
    start_http_server,
    REGISTRY,
    CollectorRegistry,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
# Use the default registry so all metrics are visible to a single scrape.
# Tests that need an isolated registry can pass `registry=CollectorRegistry()`
# to each metric constructor — but for production the default is correct.

_REGISTRY = REGISTRY

# ---------------------------------------------------------------------------
# Histogram bucket presets
# ---------------------------------------------------------------------------
# Fine-grained sub-second buckets for latency SLOs, plus a 10 s catch-all.
_LATENCY_BUCKETS = (
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0
)

# Chunk count buckets: 0-20 in steps of 1, then coarser above that.
_CHUNK_BUCKETS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 50)

# Similarity score is always 0-1.
_SIMILARITY_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# ---------------------------------------------------------------------------
# Ingestion metrics
# ---------------------------------------------------------------------------

docs_ingested_total = Counter(
    "rag_docs_ingested_total",
    "Total documents successfully ingested (after dedup).",
    ["source_type"],          # label: 'pdf' | 'text' | 'url'
)

chunks_ingested_total = Counter(
    "rag_chunks_ingested_total",
    "Total chunks written to pgvector.",
    ["source_type"],
)

dedup_skipped_total = Counter(
    "rag_dedup_skipped_total",
    "Chunks skipped because content_hash already existed (ON CONFLICT DO NOTHING).",
    ["source_type"],
)

ingestion_latency_seconds = Histogram(
    "rag_ingestion_latency_seconds",
    "End-to-end wall-clock time for a single document ingestion.",
    ["source_type"],
    buckets=_LATENCY_BUCKETS,
)

embedding_latency_seconds = Histogram(
    "rag_embedding_latency_seconds",
    "Time spent calling OpenAI embeddings API during ingestion (per batch).",
    ["source_type"],
    buckets=_LATENCY_BUCKETS,
)

# ---------------------------------------------------------------------------
# Query / Agent metrics
# ---------------------------------------------------------------------------

query_total = Counter(
    "rag_query_total",
    "Total queries handled by the RAG agent.",
    ["status"],               # label: 'success' | 'no_results' | 'error'
)

query_latency_seconds = Histogram(
    "rag_query_latency_seconds",
    "End-to-end latency for a full RAG query (embed → retrieve → generate).",
    buckets=_LATENCY_BUCKETS,
)

retrieval_latency_seconds = Histogram(
    "rag_retrieval_latency_seconds",
    "Time spent in the pgvector similarity search node.",
    buckets=_LATENCY_BUCKETS,
)

llm_latency_seconds = Histogram(
    "rag_llm_latency_seconds",
    "Time spent waiting for the OpenAI chat completion response.",
    buckets=_LATENCY_BUCKETS,
)

query_embedding_latency_seconds = Histogram(
    "rag_query_embedding_latency_seconds",
    "Time spent embedding the user query via OpenAI.",
    buckets=_LATENCY_BUCKETS,
)

chunks_retrieved = Histogram(
    "rag_chunks_retrieved",
    "Number of chunks returned by the retrieval node per query.",
    buckets=_CHUNK_BUCKETS,
)

similarity_score = Histogram(
    "rag_similarity_score",
    "Distribution of cosine similarity scores for retrieved chunks.",
    buckets=_SIMILARITY_BUCKETS,
)

# ---------------------------------------------------------------------------
# Convenience helper functions
# (thin wrappers so callers never import prometheus_client directly)
# ---------------------------------------------------------------------------

# -- Ingestion helpers -------------------------------------------------------

def inc_doc_ingested(source_type: str = "unknown") -> None:
    """Increment docs_ingested_total for the given source_type."""
    docs_ingested_total.labels(source_type=source_type).inc()


def inc_chunk_ingested(count: int = 1, source_type: str = "unknown") -> None:
    """Increment chunks_ingested_total by *count*."""
    chunks_ingested_total.labels(source_type=source_type).inc(count)


def inc_dedup_skipped(count: int = 1, source_type: str = "unknown") -> None:
    """Increment dedup_skipped_total by *count*."""
    dedup_skipped_total.labels(source_type=source_type).inc(count)


def observe_ingestion_latency(
    seconds: float, source_type: str = "unknown"
) -> None:
    ingestion_latency_seconds.labels(source_type=source_type).observe(seconds)


def observe_embedding_latency(
    seconds: float, source_type: str = "unknown"
) -> None:
    embedding_latency_seconds.labels(source_type=source_type).observe(seconds)


# -- Query helpers -----------------------------------------------------------

def inc_query(status: str = "success") -> None:
    """Increment query_total. status: 'success' | 'no_results' | 'error'."""
    query_total.labels(status=status).inc()


def observe_query_latency(seconds: float) -> None:
    query_latency_seconds.observe(seconds)


def observe_retrieval_latency(seconds: float) -> None:
    retrieval_latency_seconds.observe(seconds)


def observe_llm_latency(seconds: float) -> None:
    llm_latency_seconds.observe(seconds)


def observe_query_embedding_latency(seconds: float) -> None:
    query_embedding_latency_seconds.observe(seconds)


def observe_chunks_retrieved(count: int) -> None:
    chunks_retrieved.observe(count)


def observe_similarity_score(score: float) -> None:
    """Call once per retrieved chunk."""
    similarity_score.observe(score)


# ---------------------------------------------------------------------------
# Context managers — for use with `with` blocks in agent nodes
# ---------------------------------------------------------------------------

@contextmanager
def track_retrieval() -> Generator[None, None, None]:
    """
    Context manager: times the retrieval node and records the latency.

    Example::

        with track_retrieval():
            results = db.similarity_search(...)
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        observe_retrieval_latency(time.perf_counter() - start)


@contextmanager
def track_llm() -> Generator[None, None, None]:
    """Context manager: times the LLM generate node."""
    start = time.perf_counter()
    try:
        yield
    finally:
        observe_llm_latency(time.perf_counter() - start)


@contextmanager
def track_query_embedding() -> Generator[None, None, None]:
    """Context manager: times the embed_query node."""
    start = time.perf_counter()
    try:
        yield
    finally:
        observe_query_embedding_latency(time.perf_counter() - start)


@contextmanager
def track_ingestion(source_type: str = "unknown") -> Generator[None, None, None]:
    """Context manager: times a full document ingestion."""
    start = time.perf_counter()
    try:
        yield
    finally:
        observe_ingestion_latency(time.perf_counter() - start, source_type)


@contextmanager
def track_embedding_call(source_type: str = "unknown") -> Generator[None, None, None]:
    """Context manager: times a single OpenAI embeddings API call."""
    start = time.perf_counter()
    try:
        yield
    finally:
        observe_embedding_latency(time.perf_counter() - start, source_type)


# ---------------------------------------------------------------------------
# Metrics HTTP server
# ---------------------------------------------------------------------------

_METRICS_PORT = int(os.getenv("METRICS_PORT", "8001"))
_server_started = False


def start_metrics_server(port: int = _METRICS_PORT) -> None:
    """
    Start the Prometheus /metrics HTTP server.

    Call once at application startup (FastAPI lifespan, __main__ guard, etc.).
    Safe to call multiple times — subsequent calls are no-ops.
    """
    global _server_started
    if _server_started:
        logger.debug("Metrics server already running — skipping.")
        return
    start_http_server(port)
    _server_started = True
    logger.info("Prometheus metrics server listening on :%d/metrics", port)


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time as _time

    logging.basicConfig(level=logging.INFO)
    start_metrics_server(port=8001)
    logger.info("Emitting test observations — scrape http://localhost:8001/metrics")

    # Simulate an ingestion
    with track_ingestion("pdf"):
        with track_embedding_call("pdf"):
            _time.sleep(0.05)
        inc_chunk_ingested(count=4, source_type="pdf")
        inc_dedup_skipped(count=1, source_type="pdf")
    inc_doc_ingested("pdf")

    # Simulate a successful query
    with track_query_embedding():
        _time.sleep(0.02)
    with track_retrieval():
        _time.sleep(0.03)
    observe_chunks_retrieved(5)
    for score in [0.82, 0.75, 0.71, 0.65, 0.58]:
        observe_similarity_score(score)
    with track_llm():
        _time.sleep(0.40)
    observe_query_latency(0.50)
    inc_query("success")

    # Simulate a no-results query
    inc_query("no_results")

    logger.info("Done. Ctrl-C to exit.")
    while True:
        _time.sleep(1)
