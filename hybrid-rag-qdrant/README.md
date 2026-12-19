# Hybrid RAG with Re-ranking (Qdrant)

Retrieval that is more than "embed a PDF": **dense semantic search + BM25 keyword search,
fused with Reciprocal Rank Fusion (RRF), then re-ranked**, with citations and abstention.

```
ingest: file -> parse (page, heading) -> structure-aware chunks (hash IDs) -> dense + sparse vectors -> Qdrant
query : question -> dense top30 + BM25 top30 -> RRF -> rerank -> top5 -> LLM (cite [n]) or abstain
```

## Run it (no keys needed)
```bash
pip install -r requirements.txt
pytest -q                          # 11 tests, uses Qdrant in-memory mode
python -m eval.run_ablation        # dense vs bm25 vs hybrid vs hybrid+rerank
uvicorn app.main:app --port 8001   # API: POST /query {"question": "..."}
streamlit run ui/streamlit_app.py  # UI with retrieved passages and scores
```
With Docker and a real Qdrant server: `docker compose up` (API on :8001).

## Offline mode vs real quality
By default (`DENSE_BACKEND=auto`, `RERANK_BACKEND=auto`) it uses fastembed and a cross-encoder
**if installed** (`pip install fastembed sentence-transformers`), otherwise it falls back to a
hashing embedder and a lexical reranker so everything still runs offline.
The offline reranker cannot recognise every unanswerable question; the cross-encoder is much
better at that. Re-run the ablation after installing them and record the numbers below.
To get LLM-written answers set `LLM_BACKEND=gateway` and point it at Project 2.

## Results (sample corpus, offline backends; replace with your real corpus runs)
See `eval/results/ablation.md` (generated). Add your own documents to `data/` and extend
`eval/golden_set.jsonl` to 50+ questions for meaningful numbers.

## Design decisions
- **Hash IDs** per chunk make re-ingestion idempotent.
- **Sparse vectors with `Modifier.IDF`**: we send term frequencies, Qdrant applies IDF server side.
- **RRF** needs no score normalisation between the dense and BM25 lists.
- **Abstain** when the best rerank score is below a threshold: fewer invented answers.

## Limitations
Hashing embedder is lexical, not semantic. Tables in PDFs are flattened. Threshold needs tuning
per corpus and reranker.
