import pytest

from app.embeddings import HashingDense, SparseBM25
from app.pipeline import RAGPipeline
from app.rerank import LexicalReranker
from app.store import Store


@pytest.fixture(scope="module")
def rag():
    r = RAGPipeline(store=Store(HashingDense(), SparseBM25(), url=":memory:", collection="t"),
                    reranker=LexicalReranker())
    r.ingest_dir("data/sample_docs")
    return r


def test_ingest_is_idempotent(rag):
    before = rag.store.count()
    rag.ingest_dir("data/sample_docs")
    assert rag.store.count() == before


def test_bm25_finds_exact_identifier(rag):
    hits = rag.retrieve("E-6350", mode="bm25", top_n=3)
    assert hits and "overheated" in hits[0]["text"]


def test_hybrid_returns_relevant_doc(rag):
    hits = rag.retrieve("refund timing after inspection", mode="hybrid", top_n=3)
    assert hits[0]["doc_id"] == "acme_returns_policy"


def test_rerank_adds_scores_sorted(rag):
    hits = rag.retrieve("how often clean solar panels", mode="hybrid_rerank", top_n=5)
    scores = [h["rerank_score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_answer_has_valid_citation(rag):
    out = rag.query("What does error E-4021 mean?")
    assert not out["abstained"]
    assert out["citations"] and all(c["page"] >= 1 for c in out["citations"])
    assert "IP address" in out["answer"]


def test_abstains_when_corpus_has_no_answer(rag):
    out = rag.query("Who won the football world cup in 2018?")
    assert out["abstained"] and out["citations"] == []


def test_doc_filter_is_enforced(rag):
    hits = rag.retrieve("warranty", mode="hybrid", doc_id="solar_panel_guide", top_n=5)
    assert hits and all(h["doc_id"] == "solar_panel_guide" for h in hits)


def test_golden_set_quality_floor(rag):
    from eval.run_ablation import evaluate
    rows, abst, wrong, *_ = evaluate(rag)
    hybrid_rerank = {m: (h, r) for m, h, r, _ in rows}["hybrid_rerank"]
    assert hybrid_rerank[0] >= 0.8, "hit@5 regression"
    # The offline lexical reranker cannot separate every unanswerable question
    # (it only catches no-overlap ones). A cross-encoder does better: see README.
    assert abst >= 0.3
