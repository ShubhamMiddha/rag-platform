"""
ingestion/ingest.py – RAG Platform Document Ingestion Pipeline
===============================================================
Supports: PDFs, plain text/markdown files, web URLs
Embedding model: text-embedding-3-small (1536 dimensions)
Chunking: fixed-size, 500 tokens with 150-token overlap

How it works (plain English):
  1. LOAD   – read the document from file or URL
  2. CHUNK  – split into ~500-token pieces (like Kafka record batches –
              small enough to process, big enough to carry meaning)
  3. EMBED  – send each chunk to OpenAI, get back a 1536-dim vector
  4. STORE  – write chunk text + vector into Postgres (pgvector)
  5. EMIT   – publish an observability event to Kafka

Usage:
  python3 ingestion/ingest.py --source path/to/file.pdf
  python3 ingestion/ingest.py --source path/to/notes.md
  python3 ingestion/ingest.py --source https://example.com/article
  python3 ingestion/ingest.py --source ./docs/  # ingest entire folder
"""

import os
import sys
import time
import hashlib
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any

# ── Load .env before anything else ───────────────────────────────────
from dotenv import load_dotenv
load_dotenv()                          # reads ~/projects/rag-platform/.env

# ── Third-party imports ───────────────────────────────────────────────
import psycopg2
import psycopg2.extras                 # for execute_values (batch insert)
import tiktoken                        # counts tokens the same way OpenAI does
import requests                        # fetch web URLs
from openai import OpenAI
from pypdf import PdfReader

# ── Observability ─────────────────────────────────────────────────────
from observability.metrics import (
    inc_doc_ingested,
    inc_chunk_ingested,
    inc_dedup_skipped,
    track_ingestion,
    track_embedding_call,
)
from prometheus_client import push_to_gateway, REGISTRY
from observability.kafka_producer import emit_event, flush as kafka_flush

# ── Logging setup ─────────────────────────────────────────────────────
# In Java you'd use SLF4J + Logback. In Python, logging module is the
# standard equivalent. basicConfig sets the root logger.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
#  CONFIGURATION  (all values come from .env)
# ══════════════════════════════════════════════════════════════════════

DATABASE_URL       = os.environ["DATABASE_URL"]
OPENAI_API_KEY     = os.environ["OPENAI_API_KEY"]
PUSHGATEWAY_URL    = os.environ.get("PUSHGATEWAY_URL", "localhost:9091")

EMBEDDING_MODEL    = "text-embedding-3-small"
EMBEDDING_DIMS     = 1536
CHUNK_SIZE_TOKENS  = 500      # target size of each chunk
CHUNK_OVERLAP      = 150       # tokens shared between consecutive chunks
                               # (like a sliding window – helps the LLM not
                               # lose context at chunk boundaries)
EMBED_BATCH_SIZE   = 100      # how many chunks to send to OpenAI in one API call
                               # (OpenAI supports up to 2048 inputs per call)

# ── Detect source_type from path/url ─────────────────────────────────
def _source_type(source: str) -> str:
    """Return 'pdf', 'url', or 'text' for Prometheus label."""
    if source.startswith("http://") or source.startswith("https://"):
        return "url"
    if Path(source).suffix.lower() == ".pdf":
        return "pdf"
    return "text"


# ══════════════════════════════════════════════════════════════════════
#  STEP 1 – LOADERS
#  Each loader takes a source string and returns raw text.
#  Think of these as Kafka deserializers – they convert raw bytes
#  (PDF binary, HTML, plain text) into a usable string.
# ══════════════════════════════════════════════════════════════════════

def load_pdf(path: str) -> str:
    """Extract all text from a PDF file."""
    log.info(f"Loading PDF: {path}")
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:                       # some pages are images – skip blanks
            pages.append(text)
    log.info(f"  → Extracted {len(pages)} pages from PDF")
    return "\n\n".join(pages)


def load_text(path: str) -> str:
    """Read a plain text or markdown file."""
    log.info(f"Loading text file: {path}")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def load_url(url: str) -> str:
    """Fetch a web page and return its visible text (strips HTML tags)."""
    log.info(f"Fetching URL: {url}")
    resp = requests.get(url, timeout=15, headers={"User-Agent": "RAGBot/1.0"})
    resp.raise_for_status()

    # Simple HTML → text: remove tags with a basic approach.
    # For production you'd use BeautifulSoup – good enough for now.
    import re
    text = resp.text
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.DOTALL)
    text = re.sub(r"<style[^>]*>.*?</style>",  " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)          # strip remaining tags
    text = re.sub(r"\s{2,}", "\n", text)           # collapse whitespace
    log.info(f"  → Fetched {len(text):,} characters from URL")
    return text


def load_source(source: str) -> str:
    """
    Auto-detect source type and dispatch to the right loader.
    Like a Kafka SerdeFactory – picks the right deserializer based on type.
    """
    if source.startswith("http://") or source.startswith("https://"):
        return load_url(source)
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Source not found: {source}")
    if path.suffix.lower() == ".pdf":
        return load_pdf(source)
    # treat everything else (.txt, .md, .rst, .py, etc.) as plain text
    return load_text(source)


# ══════════════════════════════════════════════════════════════════════
#  STEP 2 – CHUNKER
#  Splits text into fixed-size token windows with overlap.
#
#  Why tokens and not characters?
#  OpenAI charges by token and has a token limit per request.
#  1 token ≈ 4 characters in English. Using tiktoken ensures our
#  chunks never exceed the model's context window.
#
#  The overlap (150 tokens) is like a consumer group reprocessing the
#  last N messages after a rebalance – it ensures continuity.
# ══════════════════════════════════════════════════════════════════════

# cl100k_base is the tokenizer used by text-embedding-3-small
_tokenizer = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, source: str) -> List[Dict[str, Any]]:
    """
    Split text into overlapping fixed-size token chunks.

    Returns a list of dicts, each representing one chunk:
        {
          "source":      "path/to/file.pdf",
          "chunk_index": 3,
          "content":     "...chunk text...",
          "token_count": 498,
          "content_hash": "sha256...",   # for deduplication
        }
    """
    tokens = _tokenizer.encode(text)
    total_tokens = len(tokens)
    log.info(f"  → Total tokens: {total_tokens:,}")

    chunks = []
    start = 0
    index = 0

    while start < total_tokens:
        end = min(start + CHUNK_SIZE_TOKENS, total_tokens)
        chunk_tokens = tokens[start:end]
        chunk_text_  = _tokenizer.decode(chunk_tokens)
        content_hash = hashlib.sha256(chunk_text_.encode()).hexdigest()

        chunks.append({
            "source":       source,
            "chunk_index":  index,
            "content":      chunk_text_,
            "token_count":  len(chunk_tokens),
            "content_hash": content_hash,
        })

        index += 1
        # slide the window forward by (CHUNK_SIZE - OVERLAP)
        # so the next chunk starts 150 tokens before where this one ended
        start += CHUNK_SIZE_TOKENS - CHUNK_OVERLAP

    log.info(f"  → Created {len(chunks)} chunks "
             f"({CHUNK_SIZE_TOKENS} tokens each, {CHUNK_OVERLAP} overlap)")
    return chunks


# ══════════════════════════════════════════════════════════════════════
#  STEP 3 – EMBEDDER
#  Sends chunks to OpenAI and gets back vectors.
#
#  We batch up to EMBED_BATCH_SIZE chunks per API call to avoid
#  per-request overhead – exactly like Kafka producer batching.
# ══════════════════════════════════════════════════════════════════════

_openai = OpenAI(api_key=OPENAI_API_KEY)


def embed_chunks(chunks: List[Dict[str, Any]], source_type: str = "unknown") -> List[Dict[str, Any]]:
    """
    Add an 'embedding' key to each chunk dict.
    Processes in batches of EMBED_BATCH_SIZE.
    Records per-batch embedding latency via Prometheus.
    """
    total   = len(chunks)
    batches = range(0, total, EMBED_BATCH_SIZE)
    log.info(f"  → Embedding {total} chunks in "
             f"{len(list(batches))} batch(es) of {EMBED_BATCH_SIZE}")

    for batch_start in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[batch_start : batch_start + EMBED_BATCH_SIZE]
        texts = [c["content"] for c in batch]

        log.info(f"    Calling OpenAI embeddings API – "
                 f"batch {batch_start // EMBED_BATCH_SIZE + 1} "
                 f"({len(texts)} chunks)...")

        # ── ✦ METRICS: time the OpenAI embeddings API call ───────────
        with track_embedding_call(source_type):
            response = _openai.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts,
            )

        # response.data is a list of Embedding objects, one per input text,
        # in the same order as the input – safe to zip directly
        for chunk, embedding_obj in zip(batch, response.data):
            chunk["embedding"] = embedding_obj.embedding  # list of 1536 floats

    log.info(f"  → Embedding complete")
    return chunks


# ══════════════════════════════════════════════════════════════════════
#  STEP 4 – STORAGE
#  Writes chunks + vectors into Postgres using psycopg2.
#
#  Key design decisions:
#  - execute_values() does a single multi-row INSERT (like JDBC
#    batch insert) instead of one INSERT per chunk.
#  - ON CONFLICT DO NOTHING deduplicates by content hash – safe to
#    re-run ingestion on the same file without creating duplicates.
#  - The vector is sent as a plain Python list; psycopg2 serialises
#    it to the '[x,y,z,...]' string format pgvector expects.
# ══════════════════════════════════════════════════════════════════════

def store_chunks(chunks: List[Dict[str, Any]]) -> int:
    """
    Batch-insert all chunks into the documents table.
    Returns the number of rows actually inserted (skips duplicates).
    """
    conn = psycopg2.connect(DATABASE_URL)
    try:
        with conn:                             # auto-commit/rollback on exit
            with conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO documents
                        (source, chunk_index, content, embedding,
                         content_hash, metadata)
                    VALUES %s
                    ON CONFLICT (content_hash) DO NOTHING
                    """,
                    [
                        (
                            c["source"],
                            c["chunk_index"],
                            c["content"],
                            str(c["embedding"]).replace(" ", ""),
                            c["content_hash"],
                            psycopg2.extras.Json({"token_count": c["token_count"]}),
                        )
                        for c in chunks
                    ],
                    page_size=100,
                )
                inserted = cur.rowcount
    finally:
        conn.close()

    log.info(f"  → Stored {inserted} new chunks in Postgres "
             f"({len(chunks) - inserted} duplicates skipped)")
    return inserted


# ══════════════════════════════════════════════════════════════════════
#  ORCHESTRATOR
#  Wires all 5 steps together for a single source.
#  Like a Spark job driver – coordinates stages, measures timing.
# ══════════════════════════════════════════════════════════════════════

def ingest(source: str) -> Dict[str, Any]:
    """
    Full ingestion pipeline for one source (file or URL).
    Returns a summary dict with counts and timing.
    """
    log.info(f"")
    log.info(f"{'═'*60}")
    log.info(f"  Ingesting: {source}")
    log.info(f"{'═'*60}")

    src_type = _source_type(source)

    # ── ✦ METRICS: time the entire ingestion ─────────────────────────
    with track_ingestion(src_type):
        t_start = time.time()

        # Step 1 – Load
        log.info("Step 1/4 – Loading document...")
        text = load_source(source)
        if not text.strip():
            raise ValueError(f"No text extracted from: {source}")

        # Step 2 – Chunk
        log.info("Step 2/4 – Chunking text...")
        chunks = chunk_text(text, source)

        # Step 3 – Embed (embedding latency tracked inside embed_chunks)
        log.info("Step 3/4 – Generating embeddings...")
        chunks = embed_chunks(chunks, source_type=src_type)

        # Step 4 – Store
        log.info("Step 4/4 – Storing in Postgres...")
        inserted = store_chunks(chunks)

        elapsed = round(time.time() - t_start, 2)

    skipped = len(chunks) - inserted

    # ── ✦ METRICS: record counts ──────────────────────────────────────
    inc_doc_ingested(src_type)
    inc_chunk_ingested(inserted, src_type)
    if skipped > 0:
        inc_dedup_skipped(skipped, src_type)

    summary = {
        "event_type":       "ingestion.completed",
        "source":           source,
        "total_chunks":     len(chunks),
        "inserted_chunks":  inserted,
        "skipped_chunks":   skipped,
        "elapsed_seconds":  elapsed,
        "embedding_model":  EMBEDDING_MODEL,
        "chunk_size_tokens": CHUNK_SIZE_TOKENS,
    }

    log.info(f"")
    log.info(f"  ✅  Done in {elapsed}s – "
             f"{inserted} new chunks stored, "
             f"{skipped} duplicates skipped")

    # Step 5 – Emit observability event
    emit_event("ingestion.completed", {
        "source":            source,
        "total_chunks":      len(chunks),
        "inserted_chunks":   inserted,
        "skipped_chunks":    skipped,
        "elapsed_seconds":   elapsed,
        "embedding_model":   EMBEDDING_MODEL,
        "chunk_size_tokens": CHUNK_SIZE_TOKENS,
    })
    kafka_flush()   # CLI exits immediately after — flush ensures delivery

    return summary


def ingest_folder(folder: str) -> None:
    """
    Ingest all supported files in a directory (non-recursive).
    Supported extensions: .pdf, .txt, .md, .rst
    """
    supported = {".pdf", ".txt", ".md", ".rst"}
    folder_path = Path(folder)
    files = [f for f in folder_path.iterdir()
             if f.is_file() and f.suffix.lower() in supported]

    if not files:
        log.warning(f"No supported files found in {folder}")
        return

    log.info(f"Found {len(files)} file(s) in {folder}")
    for f in sorted(files):
        try:
            ingest(str(f))
        except Exception as e:
            log.error(f"Failed to ingest {f}: {e}")
            # continue with next file – don't let one bad file kill the batch


# ══════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

def _push_metrics() -> None:
    """
    Push all ingestion metrics to the Prometheus Pushgateway.

    Called once at the end of main() after all ingestion is done.
    The Pushgateway holds the metrics until Prometheus scrapes it,
    so they survive the process exiting — unlike a normal /metrics endpoint.

    job="rag_ingestor" groups all ingestion metrics under one job label
    in Prometheus/Grafana. honor_labels: true in prometheus.yml preserves it.
    """
    try:
        push_to_gateway(
            PUSHGATEWAY_URL,
            job="rag_ingestor",
            registry=REGISTRY,
        )
        log.info("  → Metrics pushed to Pushgateway (%s)", PUSHGATEWAY_URL)
    except Exception as e:
        log.warning("  ⚠ Pushgateway push failed (is Docker stack running?): %s", e)


def main():
    parser = argparse.ArgumentParser(
        description="RAG Platform – Document Ingestion Pipeline"
    )
    parser.add_argument(
        "--source", required=True,
        help="File path (.pdf/.txt/.md), directory, or https:// URL"
    )
    args = parser.parse_args()

    source = args.source

    # Detect folder vs single source
    if Path(source).is_dir():
        ingest_folder(source)
    else:
        ingest(source)

    # ── ✦ METRICS: push to Pushgateway after all ingestion is done ────
    # This is the key step — without it, metrics die when this process exits.
    _push_metrics()


if __name__ == "__main__":
    main()