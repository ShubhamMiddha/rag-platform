-- ─────────────────────────────────────────────────────────────
--  RAG Platform – Postgres Initialization
--  Runs automatically on first container start.
--  Located at: infra/postgres/init.sql
-- ─────────────────────────────────────────────────────────────

-- 1. Enable the pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Documents table – stores raw text chunks + their vector embeddings
--    text-embedding-3-small produces 1536-dim vectors.
--    Adjust dimensions if you use a different model.
CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    source      TEXT        NOT NULL,
    chunk_index INTEGER     NOT NULL DEFAULT 0,
    content     TEXT        NOT NULL,
    embedding   VECTOR(1536),
    content_hash TEXT        UNIQUE,              -- sha256 of content, used for deduplication
    metadata    JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. HNSW index for fast approximate nearest-neighbour search
--    (Better for high-QPS than IVFFlat; tune m and ef_construction later)
CREATE INDEX IF NOT EXISTS documents_embedding_hnsw_idx
    ON documents
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 4. Prompt versions table – used by governance/prompt_store.py
CREATE TABLE IF NOT EXISTS prompt_versions (
    id          BIGSERIAL PRIMARY KEY,
    prompt_name TEXT        NOT NULL,
    version     INTEGER     NOT NULL DEFAULT 1,
    content     TEXT        NOT NULL,
    is_active   BOOLEAN     NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (prompt_name, version)
);

-- 5. Observability events table – mirror of Kafka events for audit
CREATE TABLE IF NOT EXISTS observability_events (
    id          BIGSERIAL PRIMARY KEY,
    event_type  TEXT        NOT NULL,
    payload     JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Confirm setup
DO $$
BEGIN
    RAISE NOTICE 'pgvector extension: %', (SELECT extversion FROM pg_extension WHERE extname = 'vector');
    RAISE NOTICE 'RAG platform schema initialised successfully.';
END $$;