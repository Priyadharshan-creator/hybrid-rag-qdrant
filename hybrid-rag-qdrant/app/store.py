from qdrant_client import QdrantClient, models

from .config import settings


class Store:
    def __init__(self, dense, sparse, url=None, collection=None):
        self.dense, self.sparse = dense, sparse
        self.collection = collection or settings.collection
        loc = url or settings.qdrant_url
        self.client = QdrantClient(":memory:") if loc == ":memory:" else QdrantClient(url=loc)
        self._ensure()

    def _ensure(self):
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            return
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": models.VectorParams(size=self.dense.dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks, batch=64):
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            texts = [c["text"] for c in part]
            dense = self.dense.embed_docs(texts)
            points = []
            for c, d in zip(part, dense):
                idx, val = self.sparse.encode_doc(c["text"])
                points.append(models.PointStruct(
                    id=c["id"],
                    vector={"dense": d, "bm25": models.SparseVector(indices=idx, values=val)},
                    payload={k: c[k] for k in ("text", "doc_id", "page", "section", "title")},
                ))
            self.client.upsert(self.collection, points=points)

    def count(self):
        return self.client.count(self.collection, exact=True).count

    def search(self, question, mode="hybrid", k=30, doc_id=None):
        flt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]) \
            if doc_id else None
        q_dense = self.dense.embed_query(question)
        idx, val = self.sparse.encode_query(question)
        q_sparse = models.SparseVector(indices=idx, values=val)
        if mode == "dense":
            res = self.client.query_points(self.collection, query=q_dense, using="dense",
                                           limit=k, query_filter=flt, with_payload=True)
        elif mode == "bm25":
            res = self.client.query_points(self.collection, query=q_sparse, using="bm25",
                                           limit=k, query_filter=flt, with_payload=True)
        else:
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=q_dense, using="dense", limit=k, filter=flt),
                    models.Prefetch(query=q_sparse, using="bm25", limit=k, filter=flt),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=k, with_payload=True)
        return [{"id": str(p.id), "score": p.score, **p.payload} for p in res.points]
