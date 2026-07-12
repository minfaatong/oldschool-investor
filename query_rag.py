#!/usr/bin/env python3
"""
Query the Trading Library RAG index.
Usage:
  python3 query_rag.py "your question here" [--top-k 5]
"""

import sys
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = Path(__file__).parent / "ebooks_rag_db"
MODEL = "all-MiniLM-L6-v2"
TOP_K = 5

def query(question: str, top_k: int = TOP_K):
    db = chromadb.PersistentClient(path=DB_PATH)
    col = db.get_collection("ebooks")
    model = SentenceTransformer(MODEL)

    emb = model.encode([question]).tolist()
    results = col.query(
        query_embeddings=emb,
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    print(f"\n{'='*70}")
    print(f"❓ Query: {question}")
    print(f"{'='*70}\n")

    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    )):
        score = 1 - dist  # cosine similarity
        title = meta.get("title", "?")
        source = meta.get("source", "?")
        chunk_idx = meta.get("chunk_index", "?")

        print(f"[{i+1}] Score: {score:.3f} | {title}")
        print(f"    Source: {source} (chunk {chunk_idx})")
        print(f"    ---")
        print(f"    {doc[:500].strip()}")
        print(f"    ...")
        print()

    return results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 query_rag.py \"your question\" [--top-k N]")
        sys.exit(1)

    question = sys.argv[1]
    top_k = TOP_K
    if "--top-k" in sys.argv:
        idx = sys.argv.index("--top-k")
        if idx + 1 < len(sys.argv):
            top_k = int(sys.argv[idx + 1])

    query(question, top_k)
