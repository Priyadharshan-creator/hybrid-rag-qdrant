import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("DENSE_BACKEND", "hashing")
os.environ.setdefault("RERANK_BACKEND", "lexical")
