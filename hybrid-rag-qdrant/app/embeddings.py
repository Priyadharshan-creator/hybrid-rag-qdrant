"""Dense + sparse (BM25-style) encoders.

Dense: fastembed (real semantic model) if installed, otherwise a deterministic hashing
embedder so everything runs offline. Sparse: hashed term frequencies; Qdrant applies IDF
server-side (Modifier.IDF), which together gives BM25-style scoring.
"""
import hashlib
import math

from .text import tokenize

SPARSE_DIM = 2 ** 20


def _h(s: str, mod: int) -> int:
    return int.from_bytes(hashlib.md5(s.encode()).digest()[:8], "big") % mod


class HashingDense:
    """Character n-gram + word hashing. Lexical, not truly semantic. For offline use/tests."""
    name = "hashing-256"
    dim = 256

    def _vec(self, text):
        v = [0.0] * self.dim
        toks = tokenize(text)
        feats = list(toks) + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for t in toks:
            feats += [t[i:i + 3] for i in range(max(1, len(t) - 2))]
        for f in feats:
            v[_h(f, self.dim)] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_docs(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FastEmbedDense:
    name = "BAAI/bge-small-en-v1.5"
    dim = 384

    def __init__(self):
        from fastembed import TextEmbedding
        self.m = TextEmbedding(self.name)

    def embed_docs(self, texts):
        return [v.tolist() for v in self.m.embed(texts)]

    def embed_query(self, text):
        return next(iter(self.m.query_embed(text))).tolist()


def make_dense(backend="auto"):
    if backend in ("auto", "fastembed"):
        try:
            return FastEmbedDense()
        except Exception:  # noqa: BLE001
            if backend == "fastembed":
                raise
    return HashingDense()


class SparseBM25:
    k1 = 1.2

    def encode_doc(self, text):
        counts: dict[int, int] = {}
        for t in tokenize(text):
            i = _h(t, SPARSE_DIM)
            counts[i] = counts.get(i, 0) + 1
        idx = sorted(counts)
        # BM25 term-frequency saturation; IDF is applied by Qdrant
        return idx, [counts[i] * (self.k1 + 1) / (counts[i] + self.k1) for i in idx]

    def encode_query(self, text):
        idx = sorted({_h(t, SPARSE_DIM) for t in tokenize(text)})
        return idx, [1.0] * len(idx)
