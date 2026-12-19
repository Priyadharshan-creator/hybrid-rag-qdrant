"""Compare dense / bm25 / hybrid / hybrid+rerank on the golden set.
Run: python -m eval.run_ablation        (writes eval/results/ablation.md)"""
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, ".")
from app.pipeline import RAGPipeline  # noqa: E402

GOLD = [json.loads(line) for line in open("eval/golden_set.jsonl") if line.strip()]
MODES = ["dense", "bm25", "hybrid", "hybrid_rerank"]


def hit_rank(passages, case, k):
    for i, p in enumerate(passages[:k], 1):
        if case["expected_substring"].lower() in " ".join(p["text"].split()).lower():
            return i
    return None


def evaluate(rag, k=5):
    answerable = [c for c in GOLD if not c["should_abstain"]]
    rows = []
    for mode in MODES:
        ranks, lat = [], []
        for c in answerable:
            t = time.time()
            ps = rag.retrieve(c["question"], mode=mode, top_n=k)
            lat.append((time.time() - t) * 1000)
            ranks.append(hit_rank(ps, c, k))
        hit = sum(r is not None for r in ranks) / len(ranks)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        rows.append((mode, hit, mrr, statistics.median(lat)))
    # abstention accuracy for the full pipeline
    unans = [c for c in GOLD if c["should_abstain"]]
    abst = sum(rag.query(c["question"])["abstained"] for c in unans) / max(1, len(unans))
    wrong_abst = sum(rag.query(c["question"])["abstained"] for c in answerable) / len(answerable)
    return rows, abst, wrong_abst, len(answerable), len(unans)


if __name__ == "__main__":
    rag = RAGPipeline()
    n = rag.ingest_dir("data/sample_docs")
    rows, abst, wrong, na, nu = evaluate(rag)
    md = [f"# Ablation results\n", f"Corpus: {n} chunks | answerable questions: {na} | unanswerable: {nu}",
          f"Dense: {rag.store.dense.name} | Reranker: {rag.reranker.name}\n",
          "| Mode | hit@5 | MRR | median latency (ms) |", "|---|---|---|---|"]
    md += [f"| {m} | {h:.2f} | {r:.2f} | {l:.1f} |" for m, h, r, l in rows]
    md += ["", f"Abstention accuracy on unanswerable questions: {abst:.2f}",
           f"Wrongly abstained on answerable questions: {wrong:.2f}"]
    out = "\n".join(md)
    pathlib.Path("eval/results/ablation.md").write_text(out)
    print(out)
