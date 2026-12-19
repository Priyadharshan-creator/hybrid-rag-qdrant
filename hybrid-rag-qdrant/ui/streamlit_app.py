"""Run: streamlit run ui/streamlit_app.py  (from the repo root)"""
import sys
sys.path.insert(0, ".")
import streamlit as st

from app.pipeline import RAGPipeline

st.set_page_config(page_title="Hybrid RAG", layout="wide")


@st.cache_resource
def get():
    r = RAGPipeline()
    r.ingest_dir("data/sample_docs")
    return r


rag = get()
st.title("Hybrid RAG: dense + BM25 + RRF + rerank")
up = st.sidebar.file_uploader("Add a document", type=["pdf", "md", "txt", "docx", "html"])
if up:
    import pathlib, tempfile
    p = pathlib.Path(tempfile.gettempdir()) / up.name
    p.write_bytes(up.getvalue())
    st.sidebar.success(f"Added {rag.ingest_path(str(p))} chunks")
q = st.text_input("Ask a question")
if q:
    out = rag.query(q)
    st.subheader("Answer")
    st.write(out["answer"])
    if out["abstained"]:
        st.warning("The system abstained: no passage was relevant enough.")
    st.caption(f"Timings (ms): {out['timings_ms']}")
    with st.expander("Retrieved passages and scores"):
        for i, p in enumerate(out["passages"], 1):
            st.markdown(f"**[{i}] {p['title']} (page {p['page']})** rerank={p.get('rerank_score', 0):.2f}")
            st.write(p["text"])
