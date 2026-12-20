# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Embeddings + FAISS index, written by hand (no framework magic) so you can explain every line.

RAG pipeline: documents -> chunks -> embedding vectors -> FAISS index.
Query time:   question -> embedding -> nearest chunks (cosine similarity) -> give to LLM.
"""
import json
import numpy as np
import faiss
from app import config
from app.schemas import Chunk


# ---------- Embeddings ----------
class Embedder:
    """Turns text into L2-normalised vectors. Normalised + inner product == cosine similarity."""

    def __init__(self, kind: str = config.EMBEDDINGS):
        self.kind = kind
        if kind == "hash":
            # Offline, no download: hashed word uni+bi-grams. Lexical, not semantic - fine for a demo/CI.
            from sklearn.feature_extraction.text import HashingVectorizer
            self.model = HashingVectorizer(n_features=4096, ngram_range=(1, 2), stop_words="english",
                                           alternate_sign=False, norm="l2")
        elif kind == "local":
            # Semantic embeddings, runs on CPU, ~90MB download once. Best free option.
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
        elif kind == "openai":
            from langchain_openai import OpenAIEmbeddings
            self.model = OpenAIEmbeddings(model="text-embedding-3-small")
        else:
            raise ValueError(kind)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.kind == "hash":
            v = self.model.transform(texts).toarray()
        elif self.kind == "local":
            v = self.model.encode(texts, normalize_embeddings=True)
        else:
            v = np.array(self.model.embed_documents(texts))
        v = np.asarray(v, dtype="float32")          # FAISS needs float32
        faiss.normalize_L2(v)                         # in-place; makes inner product = cosine
        return v


# ---------- Chunking ----------
def chunk_text(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    """Sliding window over words-ish characters.
    Why overlap: a fact split across a boundary still appears whole in one chunk."""
    text = " ".join(text.split())
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        # try to end on a sentence boundary so chunks read cleanly
        cut = text.rfind(". ", start, end)
        if cut > start + size // 2 and end < len(text):
            end = cut + 1
        out.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
        sp = text.find(" ", start)          # snap to a word boundary (no half-words)
        if 0 <= sp < end:
            start = sp + 1
    return out


def load_chunks() -> list[Chunk]:
    """Labels are chunked PER SECTION, so every chunk carries metadata (drug + section).
    Metadata = precise citations and lets us filter (e.g. only 'indications' for off-label checks)."""
    chunks: list[Chunk] = []
    for f in sorted(config.LABELS_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        for sec, txt in d["sections"].items():
            sec_short = sec.replace("_and_usage", "").replace("_and_administration", "")
            for i, c in enumerate(chunk_text(txt)):
                chunks.append(Chunk(id=f"LBL:{d['drug']}:{sec_short}:{i}", source=f"FDA label ({d.get('brand','')})",
                                    drug=d["drug"], section=sec_short, text=c))
    for f in sorted(config.TRIALS_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        for t in d["trials"]:
            txt = f"{t['title']}. Conditions: {', '.join(t['conditions'])}. {t['summary']} Primary outcome: {'; '.join(t['primary_outcomes'])}"
            for i, c in enumerate(chunk_text(txt)):
                chunks.append(Chunk(id=f"CT:{t['nct_id']}:{i}", source="ClinicalTrials.gov",
                                    drug=d["drug"], section="trial", text=c))
    return chunks


# ---------- Index ----------
class VectorStore:
    def __init__(self, index, chunks, embedder):
        self.index, self.chunks, self.embedder = index, chunks, embedder
        self.by_id = {c.id: c for c in chunks}

    @classmethod
    def build(cls):
        emb = Embedder()
        chunks = load_chunks()
        # "Contextual chunk header": embed drug + section name WITH the text. A contraindications
        # chunk often never says the word "contraindication" - the header makes it findable.
        vecs = emb.embed([f"{c.drug} {c.section.replace('_', ' ')}: {c.text}" for c in chunks])
        index = faiss.IndexFlatIP(vecs.shape[1])   # exact search; fine up to ~1M vectors
        index.add(vecs)
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(config.INDEX_DIR / "faiss.index"))
        (config.INDEX_DIR / "chunks.json").write_text(json.dumps([c.model_dump() for c in chunks]))
        (config.INDEX_DIR / "meta.json").write_text(json.dumps({"embeddings": emb.kind}))
        return cls(index, chunks, emb)

    @classmethod
    def load(cls):
        meta = json.loads((config.INDEX_DIR / "meta.json").read_text())
        index = faiss.read_index(str(config.INDEX_DIR / "faiss.index"))
        chunks = [Chunk(**c) for c in json.loads((config.INDEX_DIR / "chunks.json").read_text())]
        return cls(index, chunks, Embedder(meta["embeddings"]))   # must embed queries the same way!

    def search(self, query: str, k: int = config.TOP_K, drug: str | None = None,
               sections: list[str] | None = None, max_per_section: int | None = 2) -> list[Chunk]:
        q = self.embedder.embed([query])
        # over-fetch, then metadata-filter. Small index -> scanning a few hundred hits is cheap.
        scores, idx = self.index.search(q, min(len(self.chunks), max(k * 20, 300)))
        out, per_section = [], {}
        for s, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            c = self.chunks[i]
            if drug and c.drug != drug:
                continue
            if sections and c.section not in sections:
                continue
            # Diversity cap: real labels have a HUGE clinical_studies section (50+ chunks) that would
            # otherwise fill every slot. Max N chunks per section lets indications/warnings surface.
            key = (c.drug, c.section)
            if max_per_section and per_section.get(key, 0) >= max_per_section:
                continue
            per_section[key] = per_section.get(key, 0) + 1
            out.append(c.model_copy(update={"score": float(s)}))
            if len(out) == k:
                break
        return out


_store = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore.load()
    return _store
