# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Build the FAISS index from data/labels + data/trials.   Run: python -m ingest.build_index"""
from app.vectorstore import VectorStore

if __name__ == "__main__":
    vs = VectorStore.build()
    print(f"Indexed {len(vs.chunks)} chunks with '{vs.embedder.kind}' embeddings")
    for c in vs.search("weight loss", k=3):
        print(f"  {c.score:.3f}  {c.id}")
