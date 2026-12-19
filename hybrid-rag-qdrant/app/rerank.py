import math

from .text import content_terms, tokenize


class LexicalReranker:
    """Offline fallback: coverage of query terms + phrase bonus. Score in 0..1."""
    name = "lexical"

    def score(self, question, passages):
        q = content_terms(question)
        if not q:
            return [0.0] * len(passages)
        qset = set(q)
        bigrams = set(zip(q, q[1:]))
        out = []
        for p in passages:
            toks = tokenize(p)
            tset = set(toks)
            cover = len(qset & tset) / len(qset)
            pb = set(zip(toks, toks[1:]))
            phrase = len(bigrams & pb) / len(bigrams) if bigrams else 0.0
            out.append(min(1.0, 0.8 * cover + 0.2 * phrase))
        return out


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model="BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(model)

    def score(self, question, passages):
        raw = self.m.predict([(question, p) for p in passages])
        return [1 / (1 + math.exp(-float(s))) for s in raw]  # sigmoid -> 0..1


def make_reranker(backend="auto"):
    if backend in ("auto", "cross_encoder"):
        try:
            return CrossEncoderReranker()
        except Exception:  # noqa: BLE001
            if backend == "cross_encoder":
                raise
    return LexicalReranker()


def rerank(reranker, question, hits, top_n=5):
    if not hits:
        return []
    scores = reranker.score(question, [h["text"] for h in hits])
    ranked = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)
    return [{**h, "rerank_score": float(s)} for h, s in ranked[:top_n]]
