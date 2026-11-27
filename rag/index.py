"""Chunk the corpus (rag/ingest.py), embed it with sentence-transformers and store it in a local
ChromaDB collection (rag/chroma/, gitignored). Retrieval for the chatbot is `search()`.

Embeddings: all-MiniLM-L6-v2 (sentence-transformers), computed here and passed to Chroma, so
Chroma never downloads its own embedding model. Usage: python -m rag.index
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "raw" / "rag" / "corpus.jsonl"
DB = ROOT / "rag" / "chroma"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_CHARS, OVERLAP_CHARS = 900, 150


def chunk(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Split on paragraph (then sentence) boundaries into pieces of about `size` characters;
    consecutive pieces share about `overlap` characters of context."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for p in paras:
        if len(p) <= size:
            units.append(p)
        else:
            units += [s for s in re.split(r"(?<=[.!?])\s+", p) if s]
    out, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) + 1 > size:
            out.append(cur)
            tail = cur[-overlap:].split(" ", 1)[-1] if overlap else ""  # start at a word
            cur = f"{tail} {u}" if tail else u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur:
        out.append(cur)
    return [c[: 2 * size] for c in out]


@lru_cache(maxsize=1)
def embedder():
    """The sentence-transformers model (offline if it is already cached)."""
    from huggingface_hub import try_to_load_from_cache

    if try_to_load_from_cache(EMBED_MODEL, "config.json"):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts: list[str]) -> list[list[float]]:
    return embedder().encode(texts, batch_size=64, normalize_embeddings=True).tolist()


# Two collections (user decision 2026-11-27): background references (SWPC, DONKI) and this
# project's own reports. The project collection is searched only for questions about the
# models' accuracy and limitations (`rag.route`).
REFERENCE, PROJECT = "aurora_reference", "aurora_project"
SWPC_SOURCES = ["swpc_scales", "swpc_glossary", "swpc_discussion", "swpc_3day", "swpc_alerts"]


def collection_for(source: str) -> str:
    return PROJECT if source == "project" else REFERENCE


@lru_cache(maxsize=4)
def collection(name: str = REFERENCE):
    import chromadb

    client = chromadb.PersistentClient(path=str(DB))
    return client.get_or_create_collection(name, embedding_function=None,
                                           metadata={"hnsw:space": "cosine"})  # fmt: skip


def build() -> dict[str, int]:
    """(Re)build both collections from the corpus. Returns chunks per collection."""
    import chromadb

    docs = [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines()]
    rows: dict[str, tuple[list, list, list]] = {REFERENCE: ([], [], []), PROJECT: ([], [], [])}
    for d in docs:
        ids, texts, metas = rows[collection_for(d["source"])]
        for i, c in enumerate(chunk(d["text"])):
            ids.append(f"{d['id']}#{i}")
            texts.append(d["title"] + "\n" + c)
            metas.append({"doc_id": d["id"], "title": d["title"], "url": d["url"],
                          "source": d["source"], "chunk": i})  # fmt: skip
    client = chromadb.PersistentClient(path=str(DB))
    for name in (REFERENCE, PROJECT, "aurora_corpus"):  # aurora_corpus: the old single collection
        try:
            client.delete_collection(name)
        except Exception:
            pass
    collection.cache_clear()
    out = {}
    for name, (ids, texts, metas) in rows.items():
        col = collection(name)
        for i in range(0, len(ids), 2000):
            sl = slice(i, i + 2000)
            col.add(ids=ids[sl], documents=texts[sl], metadatas=metas[sl],
                    embeddings=embed(texts[sl]))  # fmt: skip
        out[name] = len(ids)
    return out


def search(query: str, k: int = 6, name: str = REFERENCE, sources: list[str] | None = None,
           emb: list[float] | None = None) -> list[dict]:  # fmt: skip
    """Top-`k` chunks of collection `name` for `query` (cosine similarity), optionally limited
    to `sources`."""
    where = {"source": {"$in": sources}} if sources else None
    col = collection(name)
    n = min(k, col.count())
    if n == 0:
        return []
    r = col.query(query_embeddings=[emb or embed([query])[0]], n_results=n, where=where)
    return [{"id": i, "text": t, "score": 1 - d, **m}
            for i, t, d, m in zip(r["ids"][0], r["documents"][0], r["distances"][0],
                                  r["metadatas"][0], strict=True)]  # fmt: skip


if __name__ == "__main__":
    print(f"indexed {build()} chunks into {DB}")
