import pathlib
import time

from .chunker import chunk_page
from .config import settings
from .embeddings import SparseBM25, make_dense
from .generate import ABSTAIN_MSG, citations, llm_answer
from .parsers import load_file
from .rerank import make_reranker, rerank
from .store import Store


class RAGPipeline:
    def __init__(self, store=None, reranker=None):
        self.store = store or Store(make_dense(settings.dense_backend), SparseBM25())
        self.reranker = reranker or make_reranker(settings.rerank_backend)

    def ingest_path(self, path):
        doc_id = pathlib.Path(path).stem
        chunks = []
        for page, text in load_file(path):
            chunks += chunk_page(text, doc_id, page, title=doc_id,
                                 max_words=settings.chunk_words, overlap=settings.chunk_overlap)
        self.store.upsert(chunks)
        return len(chunks)

    def ingest_dir(self, folder):
        total = 0
        for p in sorted(pathlib.Path(folder).iterdir()):
            if p.suffix.lower() in (".md", ".txt", ".pdf", ".docx", ".html", ".htm"):
                total += self.ingest_path(str(p))
        return total

    def retrieve(self, question, mode="hybrid_rerank", k=None, top_n=None, doc_id=None):
        k, top_n = k or settings.candidates, top_n or settings.top_n
        base = {"hybrid_rerank": "hybrid"}.get(mode, mode)
        hits = self.store.search(question, mode=base, k=k, doc_id=doc_id)
        if mode == "hybrid_rerank":
            return rerank(self.reranker, question, hits, top_n)
        return hits[:top_n]

    def query(self, question, doc_id=None):
        t0 = time.time()
        passages = self.retrieve(question, "hybrid_rerank", doc_id=doc_id)
        t_ret = time.time() - t0
        best = passages[0]["rerank_score"] if passages else 0.0
        if not passages or best < settings.abstain_threshold:
            return {"answer": ABSTAIN_MSG, "abstained": True, "citations": [],
                    "passages": passages, "timings_ms": {"retrieve": round(t_ret * 1000)}}
        t1 = time.time()
        ans = llm_answer(question, passages)
        return {"answer": ans, "abstained": ans.startswith(ABSTAIN_MSG[:20]),
                "citations": citations(ans, passages), "passages": passages,
                "timings_ms": {"retrieve": round(t_ret * 1000),
                               "generate": round((time.time() - t1) * 1000)}}
