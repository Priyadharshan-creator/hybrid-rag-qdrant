# Ablation results

Corpus: 14 chunks | answerable questions: 12 | unanswerable: 3
Dense: hashing-256 | Reranker: lexical

| Mode | hit@5 | MRR | median latency (ms) |
|---|---|---|---|
| dense | 0.92 | 0.70 | 0.4 |
| bm25 | 1.00 | 0.89 | 0.4 |
| hybrid | 1.00 | 0.79 | 0.8 |
| hybrid_rerank | 1.00 | 0.92 | 1.1 |

Abstention accuracy on unanswerable questions: 0.33
Wrongly abstained on answerable questions: 0.17