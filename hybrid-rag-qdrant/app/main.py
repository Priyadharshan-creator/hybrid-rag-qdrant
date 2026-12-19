import os
import shutil
import tempfile

from fastapi import FastAPI, UploadFile
from pydantic import BaseModel

from .pipeline import RAGPipeline

app = FastAPI(title="Hybrid RAG")
_rag = None


def rag() -> RAGPipeline:
    global _rag
    if _rag is None:
        _rag = RAGPipeline()
        sample = os.getenv("SAMPLE_DOCS", "data/sample_docs")
        if os.path.isdir(sample) and os.getenv("AUTO_INGEST", "1") == "1":
            _rag.ingest_dir(sample)
    return _rag


class Q(BaseModel):
    question: str
    doc_id: str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "chunks": rag().store.count()}


@app.post("/query")
def query(q: Q):
    return rag().query(q.question, doc_id=q.doc_id)


@app.post("/ingest")
async def ingest(file: UploadFile):
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix=os.path.splitext(file.filename)[0] + "_") as t:
        shutil.copyfileobj(file.file, t)
    n = rag().ingest_path(t.name)
    return {"chunks_added": n}
