#!/usr/bin/env python3
"""
verify_stack.py – RAG Platform infrastructure smoke test
Run from: ~/projects/rag-platform/
Usage:    python3 verify_stack.py

Checks every service is reachable and behaving correctly before
any application code is written.
"""

import os
import sys
import json
import time

# ── Try to load .env manually (no dotenv dependency needed) ──────────
def load_env(path=".env"):
    if not os.path.exists(path):
        print(f"[WARN] .env not found at {path}, using defaults")
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())

load_env()

POSTGRES_USER = os.environ.get("POSTGRES_USER", "raguser")
POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "ragpassword")
POSTGRES_DB = os.environ.get("POSTGRES_DB", "rag_platform")
POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.environ.get("POSTGRES_PORT", 5432))
KAFKA_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

results = []

def check(name, fn):
    """Run a check function, record pass/fail, print result."""
    try:
        detail = fn()
        print(f"  ✅  {name}: {detail}")
        results.append((name, True, detail))
    except Exception as e:
        print(f"  ❌  {name}: {e}")
        results.append((name, False, str(e)))

print("\n" + "═"*60)
print("  RAG Platform – Infrastructure Verification")
print("═"*60 + "\n")

# ── 1. Postgres ───────────────────────────────────────────────────────
print("▶  Postgres / pgvector")

def check_postgres_connect():
    import psycopg2
    conn = psycopg2.connect(
        host=POSTGRES_HOST, port=POSTGRES_PORT,
        user=POSTGRES_USER, password=POSTGRES_PASSWORD, dbname=POSTGRES_DB,
        connect_timeout=5
    )
    conn.close()
    return f"Connected to {POSTGRES_DB}@{POSTGRES_HOST}:{POSTGRES_PORT}"

def check_pgvector_extension():
    import psycopg2
    conn = psycopg2.connect(
        host=POSTGRES_HOST, port=POSTGRES_PORT,
        user=POSTGRES_USER, password=POSTGRES_PASSWORD, dbname=POSTGRES_DB
    )
    cur = conn.cursor()
    cur.execute("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';")
    row = cur.fetchone()
    conn.close()
    if not row:
        raise RuntimeError("vector extension NOT found – did init.sql run?")
    return f"vector extension v{row[1]} installed"

def check_documents_table():
    import psycopg2
    conn = psycopg2.connect(
        host=POSTGRES_HOST, port=POSTGRES_PORT,
        user=POSTGRES_USER, password=POSTGRES_PASSWORD, dbname=POSTGRES_DB
    )
    cur = conn.cursor()
    cur.execute("""
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_name = 'documents'
        ORDER BY ordinal_position;
    """)
    cols = [r[0] for r in cur.fetchall()]
    conn.close()
    if "embedding" not in cols:
        raise RuntimeError(f"'embedding' column missing. Found: {cols}")
    return f"documents table OK – columns: {cols}"

def check_vector_roundtrip():
    """Insert a tiny vector, query cosine similarity, then delete."""
    import psycopg2
    conn = psycopg2.connect(
        host=POSTGRES_HOST, port=POSTGRES_PORT,
        user=POSTGRES_USER, password=POSTGRES_PASSWORD, dbname=POSTGRES_DB
    )
    cur = conn.cursor()
    # Build a 1536-dim zero vector with a 1.0 at position 0
    test_vec = [0.0] * 1536
    test_vec[0] = 1.0
    vec_str = "[" + ",".join(str(x) for x in test_vec) + "]"
    cur.execute(
        "INSERT INTO documents (source, content, embedding) VALUES (%s, %s, %s::vector) RETURNING id",
        ("verify_test", "test chunk", vec_str)
    )
    doc_id = cur.fetchone()[0]
    cur.execute(
        "SELECT 1 - (embedding <=> %s::vector) AS cosine_sim FROM documents WHERE id = %s",
        (vec_str, doc_id)
    )
    sim = cur.fetchone()[0]
    cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
    conn.commit()
    conn.close()
    return f"Vector roundtrip OK – self-similarity = {sim:.4f} (expected 1.0)"

check("Connection", check_postgres_connect)
check("pgvector extension", check_pgvector_extension)
check("documents table", check_documents_table)
check("Vector roundtrip", check_vector_roundtrip)

# ── 2. Kafka ──────────────────────────────────────────────────────────
print("\n▶  Kafka")

def check_kafka_connect():
    from kafka import KafkaAdminClient
    client = KafkaAdminClient(
        bootstrap_servers=KAFKA_SERVERS,
        client_id="verify-script",
        request_timeout_ms=5000
    )
    brokers = client.describe_cluster()
    client.close()
    return f"Cluster reachable at {KAFKA_SERVERS}"

def check_kafka_produce_consume():
    """Produce one message, consume it back."""
    from kafka import KafkaProducer, KafkaConsumer
    topic = "rag.verify"
    payload = json.dumps({"msg": "hello-rag", "ts": time.time()}).encode()

    producer = KafkaProducer(bootstrap_servers=KAFKA_SERVERS)
    producer.send(topic, value=payload)
    producer.flush()
    producer.close()

    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=KAFKA_SERVERS,
        auto_offset_reset="earliest",
        consumer_timeout_ms=5000,
        group_id="verify-group"
    )
    received = None
    for msg in consumer:
        received = json.loads(msg.value)
        break
    consumer.close()
    if not received:
        raise RuntimeError("No message received within timeout")
    return f"Produced & consumed: {received['msg']}"

check("Broker connection", check_kafka_connect)
check("Produce → Consume roundtrip", check_kafka_produce_consume)

# ── 3. Prometheus ─────────────────────────────────────────────────────
print("\n▶  Prometheus")

def check_prometheus():
    import urllib.request
    url = "http://localhost:9090/-/healthy"
    with urllib.request.urlopen(url, timeout=5) as r:
        body = r.read().decode()
    if "Prometheus" not in body and r.status != 200:
        raise RuntimeError(f"Unexpected response: {body[:80]}")
    return "Prometheus is healthy"

def check_prometheus_targets():
    import urllib.request
    url = "http://localhost:9090/api/v1/targets"
    with urllib.request.urlopen(url, timeout=5) as r:
        data = json.loads(r.read())
    active = data["data"]["activeTargets"]
    return f"{len(active)} active target(s): {[t['labels']['job'] for t in active]}"

check("Health endpoint", check_prometheus)
check("Active targets", check_prometheus_targets)

# ── 4. Grafana ────────────────────────────────────────────────────────
print("\n▶  Grafana")

def check_grafana():
    import urllib.request
    url = "http://localhost:3000/api/health"
    with urllib.request.urlopen(url, timeout=5) as r:
        data = json.loads(r.read())
    if data.get("database") != "ok":
        raise RuntimeError(f"Grafana DB not ok: {data}")
    return f"Grafana healthy – version {data.get('version', '?')}"

def check_grafana_datasource():
    import urllib.request, base64
    user = os.environ.get("GRAFANA_USER", "admin")
    pwd = os.environ.get("GRAFANA_PASSWORD", "adminpassword")
    token = base64.b64encode(f"{user}:{pwd}".encode()).decode()
    req = urllib.request.Request(
        "http://localhost:3000/api/datasources",
        headers={"Authorization": f"Basic {token}"}
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        sources = json.loads(r.read())
    names = [s["name"] for s in sources]
    if not names:
        raise RuntimeError("No datasources provisioned yet")
    return f"Datasources: {names}"

check("Health endpoint", check_grafana)
check("Prometheus datasource", check_grafana_datasource)

# ── Summary ───────────────────────────────────────────────────────────
print("\n" + "═"*60)
passed = sum(1 for _, ok, _ in results if ok)
total = len(results)
print(f"  Result: {passed}/{total} checks passed")
if passed == total:
    print("  🎉  All systems GO – ready to write application code!")
else:
    print("  ⚠️   Some checks failed. See details above.")
    print("\n  Quick tips:")
    print("    • Not started yet?  →  docker compose up -d")
    print("    • Still starting?   →  docker compose ps  (wait for 'healthy')")
    print("    • See logs?         →  docker compose logs <service>")
print("═"*60 + "\n")

sys.exit(0 if passed == total else 1)