import os


class Settings:
    qdrant_url = os.getenv("QDRANT_URL", ":memory:")  # ":memory:" or http://localhost:6333
    collection = os.getenv("COLLECTION", "docs")
    dense_backend = os.getenv("DENSE_BACKEND", "auto")      # auto | fastembed | hashing
    rerank_backend = os.getenv("RERANK_BACKEND", "auto")    # auto | cross_encoder | lexical
    llm_backend = os.getenv("LLM_BACKEND", "extractive")    # extractive | gateway
    llm_base_url = os.getenv("LLM_BASE_URL", "http://localhost:4000")
    llm_api_key = os.getenv("LLM_API_KEY", "")
    llm_model = os.getenv("LLM_MODEL", "fast")
    candidates = int(os.getenv("CANDIDATES", "30"))
    top_n = int(os.getenv("TOP_N", "5"))
    abstain_threshold = float(os.getenv("ABSTAIN_THRESHOLD", "0.25"))
    chunk_words = int(os.getenv("CHUNK_WORDS", "180"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "30"))


settings = Settings()
