"""
governance/prompt_store.py
===========================
Prompt versioning store backed by the prompt_versions Postgres table.

Why prompt versioning?
----------------------
In production RAG systems the system prompt is as important as the model
weights — a small wording change can dramatically affect answer quality,
hallucination rate, and citation behaviour. Versioning prompts gives you:
  - Reproducibility : know exactly which prompt produced which answer
  - A/B testing     : run two prompt versions in parallel, compare metrics
  - Rollback        : instantly revert to a known-good prompt if quality drops
  - Audit trail     : who changed what and when

Java analogy: think of this as a feature flag store (LaunchDarkly / Unleash)
but for LLM prompts. The DB is the source of truth; the in-process cache is
the read-through layer.

DB schema (already exists from init.sql)
-----------------------------------------
CREATE TABLE prompt_versions (
    id          SERIAL PRIMARY KEY,
    prompt_name VARCHAR(255) NOT NULL,
    version     INTEGER      NOT NULL,
    content     TEXT         NOT NULL,
    is_active   BOOLEAN      NOT NULL DEFAULT false,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    UNIQUE (prompt_name, version)
);

Usage
-----
from governance.prompt_store import PromptStore

store = PromptStore()

# Save a new version (auto-increments version number)
version = store.save("rag_system_prompt", content="You are a precise...")

# Activate a version (deactivates all others for that prompt_name)
store.activate("rag_system_prompt", version=version)

# Get the active prompt (cached in-process, reloaded every 60s)
prompt = store.get_active("rag_system_prompt")

# Seed the DB with the current hardcoded prompt from agent.py
store.seed_defaults()
"""

from __future__ import annotations

import os
import time
import logging
from typing import Optional

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

DATABASE_URL = os.environ["DATABASE_URL"]

# How long (seconds) to cache the active prompt before re-querying Postgres.
# 60s means prompt changes propagate within a minute without a restart.
_CACHE_TTL = int(os.environ.get("PROMPT_CACHE_TTL", "60"))


# ── The default system prompt (mirrors agent.py SYSTEM_PROMPT) ───────────
# Stored here so seed_defaults() can write it to the DB on first run.
_DEFAULT_PROMPTS = {
    "rag_system_prompt": """\
You are a precise technical assistant for an ML platform engineering team.

Your job is to answer questions using ONLY the context provided below.
Rules:
- If the answer is in the context, answer clearly and completely.
- If the context is partially relevant, use what you have and say what is missing.
- If the context contains no relevant information, say exactly:
  "I couldn't find relevant information in the knowledge base for this question."
- Never fabricate facts, numbers, or technical details not present in the context.
- Always cite which source document(s) your answer comes from.
- Be concise but complete. Use bullet points for lists of items.\
""",
}


class PromptStore:
    """
    CRUD + caching interface for the prompt_versions table.

    Thread-safety: safe for concurrent reads. Writes use short-lived
    connections with autocommit off and explicit rollback on error.
    """

    def __init__(self, database_url: str = DATABASE_URL, cache_ttl: int = _CACHE_TTL):
        self._db_url   = database_url
        self._cache_ttl = cache_ttl

        # In-process cache: { prompt_name -> (content, fetched_at) }
        self._cache: dict[str, tuple[str, float]] = {}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _connect(self):
        return psycopg2.connect(self._db_url)

    def _next_version(self, cur, prompt_name: str) -> int:
        """Return max(version) + 1 for this prompt_name, or 1 if none exist."""
        cur.execute(
            "SELECT COALESCE(MAX(version), 0) FROM prompt_versions WHERE prompt_name = %s",
            (prompt_name,)
        )
        return cur.fetchone()[0] + 1

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def save(self, prompt_name: str, content: str) -> int:
        """
        Insert a new version of the prompt and return its version number.
        Does NOT activate it — call activate() separately.

        Returns the new version number.
        """
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    version = self._next_version(cur, prompt_name)
                    cur.execute(
                        """
                        INSERT INTO prompt_versions
                            (prompt_name, version, content, is_active)
                        VALUES (%s, %s, %s, false)
                        """,
                        (prompt_name, version, content)
                    )
            log.info("Saved prompt '%s' version %d", prompt_name, version)
            return version
        except Exception as e:
            log.error("Failed to save prompt '%s': %s", prompt_name, e)
            raise
        finally:
            conn.close()

    def activate(self, prompt_name: str, version: int) -> None:
        """
        Set is_active=true for the given version, false for all others.
        Runs in a single transaction — no window where zero versions are active.

        Invalidates the in-process cache so the next get_active() re-fetches.
        """
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    # Deactivate all versions for this prompt
                    cur.execute(
                        "UPDATE prompt_versions SET is_active = false WHERE prompt_name = %s",
                        (prompt_name,)
                    )
                    # Activate the requested version
                    cur.execute(
                        """
                        UPDATE prompt_versions
                           SET is_active = true
                         WHERE prompt_name = %s AND version = %s
                        """,
                        (prompt_name, version)
                    )
                    if cur.rowcount == 0:
                        raise ValueError(
                            f"Prompt '{prompt_name}' version {version} not found"
                        )
            # Bust the cache so next read picks up the new active version
            self._cache.pop(prompt_name, None)
            log.info("Activated prompt '%s' version %d", prompt_name, version)
        except Exception as e:
            log.error("Failed to activate prompt '%s' v%d: %s", prompt_name, version, e)
            raise
        finally:
            conn.close()

    def save_and_activate(self, prompt_name: str, content: str) -> int:
        """
        Convenience: save a new version and immediately activate it.
        Returns the new version number.
        """
        version = self.save(prompt_name, content)
        self.activate(prompt_name, version)
        return version

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_active(self, prompt_name: str) -> Optional[str]:
        """
        Return the content of the active version for prompt_name.

        Results are cached in-process for _CACHE_TTL seconds so the hot
        query path (agent.py generate node) never blocks on a DB round-trip
        on every single LLM call.

        Returns None if no active version exists (caller should fall back
        to the hardcoded default).
        """
        now = time.monotonic()

        # Cache hit
        if prompt_name in self._cache:
            content, fetched_at = self._cache[prompt_name]
            if now - fetched_at < self._cache_ttl:
                log.debug("Cache hit for prompt '%s'", prompt_name)
                return content

        # Cache miss / expired — fetch from DB
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT content FROM prompt_versions
                     WHERE prompt_name = %s AND is_active = true
                     ORDER BY version DESC
                     LIMIT 1
                    """,
                    (prompt_name,)
                )
                row = cur.fetchone()
        finally:
            conn.close()

        if row is None:
            log.warning("No active prompt found for '%s'", prompt_name)
            return None

        content = row[0]
        self._cache[prompt_name] = (content, now)
        log.debug("Fetched active prompt '%s' from DB", prompt_name)
        return content

    def get_version(self, prompt_name: str, version: int) -> Optional[str]:
        """Fetch a specific version by number (bypasses cache). Useful for auditing."""
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT content FROM prompt_versions WHERE prompt_name = %s AND version = %s",
                    (prompt_name, version)
                )
                row = cur.fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def list_versions(self, prompt_name: str) -> list[dict]:
        """
        Return all versions for a prompt as a list of dicts, newest first.
        Useful for CLI inspection or a future admin UI.
        """
        conn = self._connect()
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, prompt_name, version, is_active, created_at,
                           LEFT(content, 120) AS content_preview
                      FROM prompt_versions
                     WHERE prompt_name = %s
                     ORDER BY version DESC
                    """,
                    (prompt_name,)
                )
                return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Seeding
    # ------------------------------------------------------------------

    def seed_defaults(self) -> None:
        """
        Write the hardcoded default prompts to the DB if they don't exist yet.

        Safe to call on every startup — uses INSERT ... ON CONFLICT DO NOTHING
        so it's idempotent. Activates version 1 if no active version exists.

        Call this once from agent.py at startup so the DB is always populated.
        """
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    for name, content in _DEFAULT_PROMPTS.items():
                        # Insert version 1 only if this prompt has never been saved
                        cur.execute(
                            """
                            INSERT INTO prompt_versions
                                (prompt_name, version, content, is_active)
                            VALUES (%s, 1, %s, false)
                            ON CONFLICT (prompt_name, version) DO NOTHING
                            """,
                            (name, content)
                        )

                        # Activate version 1 if no active version exists yet
                        cur.execute(
                            "SELECT COUNT(*) FROM prompt_versions WHERE prompt_name = %s AND is_active = true",
                            (name,)
                        )
                        active_count = cur.fetchone()[0]
                        if active_count == 0:
                            cur.execute(
                                "UPDATE prompt_versions SET is_active = true WHERE prompt_name = %s AND version = 1",
                                (name,)
                            )
                            log.info("Seeded and activated default prompt '%s' v1", name)
                        else:
                            log.debug("Prompt '%s' already seeded — skipping", name)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Module-level singleton — imported directly by agent.py
# ---------------------------------------------------------------------------

_store = PromptStore()


def get_active_prompt(prompt_name: str, fallback: Optional[str] = None) -> str:
    """
    Module-level convenience function for agent.py.

    Returns the active prompt from the DB, or `fallback` if none is found.
    This means agent.py can replace its hardcoded SYSTEM_PROMPT constant with:

        from governance.prompt_store import get_active_prompt
        SYSTEM_PROMPT = get_active_prompt("rag_system_prompt", fallback=_HARDCODED)
    """
    content = _store.get_active(prompt_name)
    if content is None:
        if fallback is not None:
            log.warning(
                "No active DB prompt for '%s' — using fallback", prompt_name
            )
            return fallback
        raise RuntimeError(
            f"No active prompt found for '{prompt_name}' and no fallback provided."
        )
    return content


def seed_defaults() -> None:
    """Module-level convenience wrapper for agent.py startup."""
    _store.seed_defaults()


# ---------------------------------------------------------------------------
# CLI — inspect / manage prompts from the terminal
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s"
    )

    parser = argparse.ArgumentParser(description="RAG Platform – Prompt Store CLI")
    sub = parser.add_subparsers(dest="cmd")

    # seed
    sub.add_parser("seed", help="Seed default prompts into the DB")

    # list
    p_list = sub.add_parser("list", help="List all versions of a prompt")
    p_list.add_argument("name", help="prompt_name")

    # show
    p_show = sub.add_parser("show", help="Show content of active prompt")
    p_show.add_argument("name", help="prompt_name")
    p_show.add_argument("--version", type=int, default=None,
                        help="Specific version (default: active)")

    # save
    p_save = sub.add_parser("save", help="Save a new version from a file")
    p_save.add_argument("name", help="prompt_name")
    p_save.add_argument("file", help="Path to text file containing the prompt")
    p_save.add_argument("--activate", action="store_true",
                        help="Immediately activate the new version")

    # activate
    p_act = sub.add_parser("activate", help="Activate a specific version")
    p_act.add_argument("name", help="prompt_name")
    p_act.add_argument("version", type=int, help="Version number to activate")

    args = parser.parse_args()
    store = PromptStore()

    if args.cmd == "seed":
        store.seed_defaults()
        print("✅  Default prompts seeded.")

    elif args.cmd == "list":
        rows = store.list_versions(args.name)
        if not rows:
            print(f"No versions found for '{args.name}'")
        else:
            print(f"\n{'Ver':>4}  {'Active':>6}  {'Created':<26}  Preview")
            print("─" * 80)
            for r in rows:
                active = "✅" if r["is_active"] else "  "
                print(f"{r['version']:>4}  {active:>6}  {str(r['created_at']):<26}  {r['content_preview']!r}")

    elif args.cmd == "show":
        if args.version:
            content = store.get_version(args.name, args.version)
        else:
            content = store.get_active(args.name)
        if content is None:
            print(f"Not found.")
        else:
            print(content)

    elif args.cmd == "save":
        with open(args.file, "r") as f:
            content = f.read()
        if args.activate:
            version = store.save_and_activate(args.name, content)
            print(f"✅  Saved and activated '{args.name}' version {version}")
        else:
            version = store.save(args.name, content)
            print(f"✅  Saved '{args.name}' version {version} (not yet active)")

    elif args.cmd == "activate":
        store.activate(args.name, args.version)
        print(f"✅  Activated '{args.name}' version {args.version}")

    else:
        parser.print_help()