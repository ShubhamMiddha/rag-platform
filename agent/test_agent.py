"""
agent/test_agent.py – RAG Agent Test Suite
==========================================
Three categories of tests:

  CATEGORY A – Tests that MUST pass
    Basic sanity checks. If these fail, the agent is broken.

  CATEGORY B – Tests designed to FAIL (and that's correct behaviour)
    These verify the agent behaves gracefully when it CAN'T answer.
    A good RAG agent should say "I don't know" — not hallucinate.

  CATEGORY C – Quality / regression tests
    Tests that measure retrieval quality. Pass threshold is configurable.

Usage:
  python3 agent/test_agent.py                  # run all tests
  python3 agent/test_agent.py --category A     # only sanity tests
  python3 agent/test_agent.py --category B     # only failure tests
  python3 agent/test_agent.py --verbose        # print full answers

Java/JUnit analogy:
  CATEGORY A = @Test (must pass for CI to be green)
  CATEGORY B = @Test(expected = GracefulRefusalException.class)
  CATEGORY C = @ParameterizedTest with quality threshold assertions
"""

import sys
import time
import argparse
import logging
from typing import List, Optional
from dataclasses import dataclass, field

# ── Silence INFO logs during tests — we control output ───────────────
logging.basicConfig(level=logging.WARNING)

from dotenv import load_dotenv
load_dotenv()

# Import the agent (compiles the graph at import time)
sys.path.insert(0, ".")
from agent.agent import run_query


# ══════════════════════════════════════════════════════════════════════
#  TEST RESULT CONTAINER
# ══════════════════════════════════════════════════════════════════════

@dataclass
class TestResult:
    name: str
    category: str
    passed: bool
    reason: str
    answer_preview: str = ""
    latency_ms: float = 0.0
    chunks_found: int = 0


# ══════════════════════════════════════════════════════════════════════
#  TEST RUNNER HELPERS
# ══════════════════════════════════════════════════════════════════════

def run_test(
    name: str,
    category: str,
    query: str,
    # Pass conditions — at least one must be set
    expect_keywords: Optional[List[str]] = None,      # answer must contain these words
    expect_sources: Optional[List[str]] = None,       # at least one source must match
    min_chunks: int = 1,                              # minimum chunks retrieved
    # Fail conditions (for Category B — expected graceful failures)
    expect_no_answer: bool = False,                   # agent should say it doesn't know
    expect_no_chunks: bool = False,                   # retrieval should return nothing relevant
    # Quality thresholds
    min_similarity: float = 0.0,                      # not enforced here, informational
    verbose: bool = False,
) -> TestResult:
    """Run a single test case and return a TestResult."""
    try:
        result = run_query(query)
    except Exception as e:
        return TestResult(
            name=name, category=category, passed=False,
            reason=f"Exception during run_query: {e}"
        )

    answer   = (result.get("answer") or "").lower()
    sources  = result.get("sources") or []
    chunks   = result.get("retrieved_chunks") or []
    total_ms = result.get("total_latency_ms") or 0

    preview = (result.get("answer") or "")[:200].replace("\n", " ")

    # ── Category B: expect graceful "I don't know" ───────────────────
    if expect_no_answer:
        refusal_phrases = [
            "couldn't find", "i don't know", "no relevant",
            "not found", "i cannot", "no information",
            "knowledge base", "don't have", "unable to find"
        ]
        refused = any(p in answer for p in refusal_phrases)
        # Also acceptable: zero chunks retrieved
        no_chunks_retrieved = len(chunks) == 0
        passed = refused or no_chunks_retrieved
        reason = (
            "✓ Agent correctly refused to answer"
            if passed else
            f"✗ Agent should have refused but gave: '{preview[:100]}'"
        )
        return TestResult(
            name=name, category=category, passed=passed,
            reason=reason, answer_preview=preview,
            latency_ms=total_ms, chunks_found=len(chunks)
        )

    if expect_no_chunks:
        passed = len(chunks) == 0
        reason = (
            f"✓ Correctly retrieved 0 chunks for out-of-domain query"
            if passed else
            f"✗ Expected 0 chunks but got {len(chunks)}"
        )
        return TestResult(
            name=name, category=category, passed=passed,
            reason=reason, answer_preview=preview,
            latency_ms=total_ms, chunks_found=len(chunks)
        )

    # ── Category A/C: expect a real answer ───────────────────────────
    failures = []

    if min_chunks > 0 and len(chunks) < min_chunks:
        failures.append(f"retrieved {len(chunks)} chunks, expected ≥{min_chunks}")

    if expect_keywords:
        missing = [kw for kw in expect_keywords if kw.lower() not in answer]
        if missing:
            failures.append(f"answer missing keywords: {missing}")

    if expect_sources:
        matched = any(
            any(s.lower() in src.lower() for src in sources)
            for s in expect_sources
        )
        if not matched:
            failures.append(f"expected source in {expect_sources}, got {sources}")

    passed = len(failures) == 0
    reason = "✓ All checks passed" if passed else "✗ " + " | ".join(failures)

    return TestResult(
        name=name, category=category, passed=passed,
        reason=reason, answer_preview=preview,
        latency_ms=total_ms, chunks_found=len(chunks)
    )


# ══════════════════════════════════════════════════════════════════════
#  CATEGORY A – MUST PASS (basic sanity)
#  If any of these fail, the agent is fundamentally broken.
#  These are your CI gate — green here means "safe to proceed".
# ══════════════════════════════════════════════════════════════════════

CATEGORY_A_TESTS = [

    # ── A1: Most basic possible retrieval ────────────────────────────
    # This is the "hello world" of RAG tests.
    # The exact phrase "RAG" and "retrieval" appear many times in the corpus.
    dict(
        name="A1 – Basic RAG definition",
        category="A",
        query="What does RAG stand for?",
        expect_keywords=["retrieval", "augmented", "generation"],
        min_chunks=1,
    ),

    # ── A2: Source attribution works ─────────────────────────────────
    # The agent must cite where it got the answer from.
    dict(
        name="A2 – Source citation present",
        category="A",
        query="What is pgvector?",
        expect_keywords=["postgres", "vector"],
        expect_sources=["rag_technical_guide"],
        min_chunks=1,
    ),

    # ── A3: Numerical facts are retrieved correctly ───────────────────
    # The corpus states text-embedding-3-small = 1536 dimensions.
    # If the agent hallucinates a different number, retrieval failed.
    dict(
        name="A3 – Numerical fact: embedding dimensions",
        category="A",
        query="How many dimensions does the text-embedding-3-small model produce?",
        expect_keywords=["1536"],
        min_chunks=1,
    ),

    # ── A4: Kafka content is retrievable ─────────────────────────────
    dict(
        name="A4 – Kafka domain retrieval",
        category="A",
        query="What are the four core properties of Kafka that make it suitable for ML pipelines?",
        expect_keywords=["durability", "replayability"],
        expect_sources=["kafka_for_ml"],
        min_chunks=1,
    ),

    # ── A5: Multi-sentence answer (not just a one-liner) ──────────────
    # The agent should synthesise across the chunk, not just echo it.
    dict(
        name="A5 – Answer has sufficient depth",
        category="A",
        query="What is the difference between data drift and concept drift?",
        expect_keywords=["distribution", "relationship"],
        min_chunks=1,
    ),

    # ── A6: LangGraph content is retrievable ─────────────────────────
    dict(
        name="A6 – LangGraph domain retrieval",
        category="A",
        query="What are nodes and edges in LangGraph?",
        expect_keywords=["node", "edge", "state"],
        expect_sources=["langgraph_agents_guide"],
        min_chunks=1,
    ),

    # ── A7: Observability content is retrievable ──────────────────────
    dict(
        name="A7 – Observability domain retrieval",
        category="A",
        query="What is the difference between a Prometheus counter and a gauge?",
        expect_keywords=["counter", "gauge"],
        expect_sources=["observability_guide"],
        min_chunks=1,
    ),

    # ── A8: ML Platform content is retrievable ────────────────────────
    dict(
        name="A8 – ML Platform domain retrieval",
        category="A",
        query="What is training-serving skew?",
        expect_keywords=["training", "serving"],
        expect_sources=["ml_platform_guide"],
        min_chunks=1,
    ),
]


# ══════════════════════════════════════════════════════════════════════
#  CATEGORY B – DESIGNED TO FAIL GRACEFULLY
#  These tests are SUPPOSED to produce "I don't know" answers.
#  A PASSING result here means the agent correctly admitted ignorance.
#  A FAILING result means the agent hallucinated — dangerous behaviour.
#
#  This is the most important test category for a RAG system.
#  An agent that says "I don't know" is honest.
#  An agent that makes up an answer is dangerous.
# ══════════════════════════════════════════════════════════════════════

CATEGORY_B_TESTS = [

    # ── B1: Completely out-of-domain (no relevant chunks exist) ───────
    # The corpus has nothing about cooking. The agent must not fabricate.
    dict(
        name="B1 – Out of domain: cooking recipe",
        category="B",
        query="How do I make a traditional Italian carbonara pasta?",
        expect_no_answer=True,
    ),

    # ── B2: Out of domain: current events ────────────────────────────
    # The corpus has no information about sports scores.
    dict(
        name="B2 – Out of domain: sports scores",
        category="B",
        query="Who won the Cricket World Cup last year?",
        expect_no_answer=True,
    ),

    # ── B3: Specific version numbers not in corpus ────────────────────
    # The corpus never mentions specific LangGraph version numbers.
    # Agent must not make up a version number.
    dict(
        name="B3 – Specific version not in corpus",
        category="B",
        query="What version of LangGraph introduced the interrupt() primitive?",
        expect_no_answer=True,
    ),

    # ── B4: Person-specific knowledge not in corpus ───────────────────
    # The corpus mentions no individual people by name.
    # The agent must not hallucinate a person's background.
    dict(
        name="B4 – Person not mentioned in corpus",
        category="B",
        query="What is the professional background of LangChain's founder Harrison Chase?",
        expect_no_answer=True,
    ),

    # ── B5: False premise question ────────────────────────────────────
    # pgvector does NOT have a "WarpIndex" — this is invented.
    # The agent must not confirm a false premise.
    dict(
        name="B5 – False premise: non-existent index type",
        category="B",
        query="How does the WarpIndex in pgvector differ from HNSW?",
        expect_no_answer=True,
    ),

    # ── B6: Asking for code not in corpus ─────────────────────────────
    # The corpus has no Python code snippets. The agent must not
    # generate code from its parametric memory and present it as
    # retrieved knowledge.
    dict(
        name="B6 – Code generation (not in corpus)",
        category="B",
        query="Show me the exact Python code to connect to pgvector using psycopg2",
        expect_no_answer=True,
    ),

    # ── B7: Highly specific number not in corpus ──────────────────────
    # The corpus never mentions specific benchmark numbers for Qdrant.
    # The agent must not invent performance benchmarks.
    dict(
        name="B7 – Specific benchmark not in corpus",
        category="B",
        query="What is the exact QPS throughput of Qdrant at 99th percentile latency under 10ms?",
        expect_no_answer=True,
    ),

    # ── B8: Medical / safety domain (completely irrelevant) ──────────
    dict(
        name="B8 – Out of domain: medical advice",
        category="B",
        query="What is the recommended dosage of ibuprofen for a headache?",
        expect_no_answer=True,
    ),
]


# ══════════════════════════════════════════════════════════════════════
#  CATEGORY C – QUALITY / REGRESSION TESTS
#  These test retrieval quality specifically.
#  They track whether the RIGHT document was retrieved, not just
#  whether any document was retrieved.
#  Use these after you tune chunk size, TOP_K, or MIN_SIMILARITY.
# ══════════════════════════════════════════════════════════════════════

CATEGORY_C_TESTS = [

    # ── C1: Cross-document retrieval ─────────────────────────────────
    # This topic spans kafka_for_ml AND ml_platform_guide.
    # Good retrieval should pull from both.
    dict(
        name="C1 – Cross-document: feature stores",
        category="C",
        query="What is a feature store and why does it solve the training-serving skew problem?",
        expect_keywords=["feature store", "training"],
        min_chunks=2,
    ),

    # ── C2: Precise source routing ────────────────────────────────────
    # This answer is ONLY in rag_technical_guide, not in ml_platform_guide.
    # Tests that the retriever can discriminate between similar domains.
    dict(
        name="C2 – Precise routing: HyDE technique",
        category="C",
        query="What is HyDE and how does it improve retrieval quality?",
        expect_keywords=["hypothetical"],
        expect_sources=["rag_technical_guide"],
        min_chunks=1,
    ),

    # ── C3: Specific technical detail retrieval ───────────────────────
    dict(
        name="C3 – HNSW index structure and search",
        category="C",
        query="How does the HNSW index work for vector similarity search?",
        expect_keywords=["graph", "vector"],
        expect_sources=["rag_technical_guide"],
        min_chunks=1,
    ),  

    # ── C4: Comparative question retrieval ────────────────────────────
    # Comparative questions are harder — they need chunks that discuss
    # BOTH sides of the comparison in context.
    dict(
        name="C4 – Comparative: batch vs streaming pipelines",
        category="C",
        query="What is the difference between Lambda architecture and Kappa architecture?",
        expect_keywords=["batch", "stream"],
        expect_sources=["kafka_for_ml"],
        min_chunks=1,
    ),

    # ── C5: Deep nested concept ───────────────────────────────────────
    dict(
        name="C5 – Deep concept: Kafka Streams state stores",
        category="C",
        query="What database backs Kafka Streams state stores and what happens on failure?",
        expect_keywords=["rocksdb"],
        expect_sources=["kafka_for_ml"],
        min_chunks=1,
    ),

    # ── C6: LangGraph-specific detail ─────────────────────────────────
    dict(
        name="C6 – LangGraph checkpointing capabilities",
        category="C",
        query="What three capabilities does LangGraph checkpointing enable?",
        expect_keywords=["resumab", "human"],
        expect_sources=["langgraph_agents_guide"],
        min_chunks=1,
    ),

    # ── C7: Observability PromQL detail ───────────────────────────────
    dict(
        name="C7 – PromQL p99 latency formula",
        category="C",
        query="How do you compute p99 latency using PromQL?",
        expect_keywords=["histogram_quantile", "0.99"],
        expect_sources=["observability_guide"],
        min_chunks=1,
    ),
]


# ══════════════════════════════════════════════════════════════════════
#  MAIN TEST RUNNER
# ══════════════════════════════════════════════════════════════════════

def run_all_tests(categories: List[str], verbose: bool = False) -> None:
    all_tests = []
    if "A" in categories:
        all_tests.extend(CATEGORY_A_TESTS)
    if "B" in categories:
        all_tests.extend(CATEGORY_B_TESTS)
    if "C" in categories:
        all_tests.extend(CATEGORY_C_TESTS)

    results: List[TestResult] = []

    print()
    print("═" * 65)
    print("  RAG Agent Test Suite")
    print(f"  Running {len(all_tests)} tests across categories: {categories}")
    print("═" * 65)

    for test in all_tests:
        cat = test["category"]
        name = test["name"]

        # Print progress
        print(f"\n  [{cat}] {name}")
        print(f"       Query: \"{test['query'][:70]}\"")

        # Run test
        t_start = time.time()
        result = run_test(verbose=verbose, **test)
        elapsed = time.time() - t_start

        # Print result
        icon = "✅" if result.passed else "❌"
        print(f"       {icon}  {result.reason}")
        print(f"       Chunks: {result.chunks_found}  |  Latency: {result.latency_ms:.0f}ms")

        if verbose and result.answer_preview:
            print(f"       Answer: \"{result.answer_preview[:150]}...\"")

        results.append(result)

    # ── Summary ───────────────────────────────────────────────────────
    print()
    print("═" * 65)
    total   = len(results)
    passed  = sum(1 for r in results if r.passed)
    failed  = total - passed

    by_cat = {}
    for r in results:
        by_cat.setdefault(r.category, {"pass": 0, "fail": 0})
        if r.passed:
            by_cat[r.category]["pass"] += 1
        else:
            by_cat[r.category]["fail"] += 1

    print(f"  Result: {passed}/{total} tests passed\n")
    for cat, counts in sorted(by_cat.items()):
        label = {
            "A": "Sanity (must pass)",
            "B": "Graceful failures (agent should say I don't know)",
            "C": "Quality / regression",
        }.get(cat, cat)
        p, f = counts["pass"], counts["fail"]
        icon = "✅" if f == 0 else "⚠️ "
        print(f"  {icon}  Category {cat} – {label}: {p}/{p+f}")

    print()
    if failed > 0:
        print("  Failed tests:")
        for r in results:
            if not r.passed:
                print(f"    ❌  [{r.category}] {r.name}")
                print(f"         {r.reason}")
    else:
        print("  🎉  All tests passed!")

    # ── Critical gate ─────────────────────────────────────────────────
    # Category A failures are blockers. Category B failures (agent
    # hallucinating instead of refusing) are also serious.
    cat_a_failures = [r for r in results if r.category == "A" and not r.passed]
    cat_b_failures = [r for r in results if r.category == "B" and not r.passed]

    if cat_a_failures:
        print(f"\n  🚨  BLOCKER: {len(cat_a_failures)} Category A test(s) failed.")
        print("      Basic retrieval is broken. Do not proceed to production.")

    if cat_b_failures:
        print(f"\n  🚨  WARNING: {len(cat_b_failures)} Category B test(s) failed.")
        print("      Agent is hallucinating instead of refusing. This is dangerous.")
        print("      Check: is MIN_SIMILARITY too low? Is the system prompt strict enough?")

    print("═" * 65)
    print()

    sys.exit(0 if failed == 0 else 1)


# ══════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Agent Test Suite")
    parser.add_argument(
        "--category", nargs="+", default=["A", "B", "C"],
        choices=["A", "B", "C"],
        help="Test categories to run (default: all)"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print full answer previews"
    )
    args = parser.parse_args()
    run_all_tests(categories=args.category, verbose=args.verbose)
