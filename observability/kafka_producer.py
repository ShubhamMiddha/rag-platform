"""
observability/kafka_producer.py
================================
Shared Kafka event producer used by both ingest.py and agent.py.

Replaces the inline _emit_kafka_event() / emit_kafka_event() functions
that exist in both files with a single, well-structured helper.

Design decisions
----------------
- Singleton producer: creating a KafkaProducer is expensive (TCP handshake,
  metadata fetch). We create it once per process and reuse it — exactly like
  a connection pool in JDBC.
- Non-blocking best-effort: Kafka emission must NEVER break the ingestion or
  query pipeline. All failures are caught and logged as warnings.
- Structured events: every event has a standard envelope
  (event_type, timestamp, source_service) so downstream consumers can filter
  and route without parsing the payload.
- Graceful shutdown: atexit hook flushes and closes the producer cleanly
  when the process exits, so no events are lost on Ctrl-C.

Usage
-----
from observability.kafka_producer import emit_event

# In ingest.py
emit_event("ingestion.completed", {
    "source": source,
    "total_chunks": len(chunks),
    "inserted_chunks": inserted,
    "skipped_chunks": skipped,
    "elapsed_seconds": elapsed,
    "embedding_model": EMBEDDING_MODEL,
    "chunk_size_tokens": CHUNK_SIZE_TOKENS,
})

# In agent.py
emit_event("query.completed", {
    "query": query,
    "chunks_retrieved": len(chunks),
    "sources": sources,
    "retrieval_latency_ms": retrieval_ms,
    "llm_latency_ms": llm_ms,
    "total_latency_ms": total_ms,
})
"""

from __future__ import annotations

import os
import json
import atexit
import logging
import datetime
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration  (read from environment — same .env as the rest of the stack)
# ---------------------------------------------------------------------------

_KAFKA_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
_KAFKA_TOPIC   = os.environ.get("KAFKA_TOPIC_OBSERVABILITY", "rag.observability.events")

# ---------------------------------------------------------------------------
# Singleton producer
# ---------------------------------------------------------------------------

_producer = None          # KafkaProducer instance, created lazily on first use
_producer_failed = False  # if Kafka is unreachable, stop retrying every call


def _get_producer():
    """
    Return the shared KafkaProducer, creating it on first call.

    Lazy init means import time is fast even when Kafka is not running.
    Sets _producer_failed=True permanently if Kafka is unreachable so we
    don't retry the expensive TCP handshake on every subsequent call.
    """
    global _producer, _producer_failed

    if _producer_failed:
        return None

    if _producer is not None:
        return _producer

    try:
        from kafka import KafkaProducer

        _producer = KafkaProducer(
            bootstrap_servers=_KAFKA_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            # Key serializer — event_type string as bytes for log compaction
            key_serializer=lambda k: k.encode("utf-8") if k else None,
            # Reliability settings appropriate for observability (not transactional)
            acks=1,                    # leader ack only — fast, tolerates follower lag
            retries=3,                 # retry transient errors
            retry_backoff_ms=200,
            request_timeout_ms=5000,
            # Batching — small events, so keep linger low
            linger_ms=50,              # wait up to 50ms to batch multiple events
            batch_size=16384,          # 16KB batch (Kafka default)
        )

        # Register shutdown hook — flush + close on process exit
        atexit.register(_shutdown_producer)

        log.info("Kafka producer initialised → %s  topic=%s",
                 _KAFKA_SERVERS, _KAFKA_TOPIC)
        return _producer

    except Exception as e:
        _producer_failed = True
        log.warning(
            "Kafka producer init failed (is Docker stack running?): %s — "
            "all emit_event() calls will be silently skipped.", e
        )
        return None


def _shutdown_producer() -> None:
    """Flush and close the producer on process exit."""
    global _producer
    if _producer is not None:
        try:
            _producer.flush(timeout=5)
            _producer.close(timeout=5)
            log.debug("Kafka producer flushed and closed.")
        except Exception as e:
            log.warning("Error shutting down Kafka producer: %s", e)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def emit_event(
    event_type: str,
    payload: Dict[str, Any],
    source_service: str = "rag-platform",
    topic: Optional[str] = None,
) -> None:
    """
    Publish a structured observability event to Kafka.

    Parameters
    ----------
    event_type      : dot-namespaced string, e.g. "ingestion.completed"
    payload         : dict of event-specific fields (merged into the envelope)
    source_service  : string tag identifying which service emitted the event
    topic           : override the default topic (rarely needed)

    Event envelope (what lands in Kafka)
    ------------------------------------
    {
        "event_type":     "ingestion.completed",
        "timestamp":      "2025-01-15T10:23:45.123456Z",   # UTC ISO-8601
        "source_service": "rag-platform",
        # ... all fields from payload merged in ...
        "source": "kafka_for_ml.md",
        "inserted_chunks": 4,
        ...
    }

    Failures are always caught — Kafka unavailability must never
    propagate to the ingestion or query pipeline.
    """
    producer = _get_producer()
    if producer is None:
        return   # Kafka unreachable — silently skip (already warned at init)

    # Build the standard envelope
    event = {
        "event_type":     event_type,
        "timestamp":      datetime.datetime.utcnow().isoformat() + "Z",
        "source_service": source_service,
        **payload,          # merge caller's fields in — payload can override nothing
    }

    target_topic = topic or _KAFKA_TOPIC

    try:
        future = producer.send(
            target_topic,
            key=event_type,   # partition by event_type for ordered consumption
            value=event,
        )
        # Non-blocking: don't call future.get() — we don't want to block the
        # hot path waiting for broker ack. The atexit flush handles delivery.
        log.debug("Kafka event queued → topic=%s  event_type=%s",
                  target_topic, event_type)

    except Exception as e:
        # BufferError if the internal send buffer is full, or other transient errors
        log.warning("Kafka emit failed for event_type=%s: %s", event_type, e)


def flush() -> None:
    """
    Block until all queued events are delivered to the broker.

    Call this explicitly in CLI scripts (ingest.py) that exit immediately
    after processing — without it the atexit hook may not have enough time.
    """
    global _producer
    if _producer is not None:
        try:
            _producer.flush(timeout=10)
            log.debug("Kafka producer flushed.")
        except Exception as e:
            log.warning("Kafka flush failed: %s", e)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time
    logging.basicConfig(level=logging.DEBUG,
                        format="%(asctime)s  %(levelname)-8s  %(message)s")

    log.info("Emitting test events to topic: %s", _KAFKA_TOPIC)

    emit_event("ingestion.completed", {
        "source": "test_document.md",
        "total_chunks": 6,
        "inserted_chunks": 5,
        "skipped_chunks": 1,
        "elapsed_seconds": 2.34,
        "embedding_model": "text-embedding-3-small",
        "chunk_size_tokens": 500,
    })

    emit_event("query.completed", {
        "query": "What is a feature store?",
        "chunks_retrieved": 5,
        "sources": ["ml_platform_guide.md"],
        "retrieval_latency_ms": 55.1,
        "llm_latency_ms": 1750.0,
        "total_latency_ms": 5800.0,
    })

    flush()
    log.info("Done. Check Kafka UI at http://localhost:8080")