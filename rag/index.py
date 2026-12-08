"""builds the chatbot's search index. splits the corpus (from ingest.py) into chunks,
embeds them with all-MiniLM-L6-v2 and saves them in chromadb (rag/chroma/, not in git).
search() is what the chatbot uses to look things up.

we do the embedding ourselves so chroma doesnt download its own model.
run: python -m rag.index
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
    """splits text into ~900 character chunks at paragraph/sentence breaks, with ~150
    characters overlap between chunks"""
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
            tail = cur[-overlap:].split(" ", 1)[-1] if overlap else ""  # dont cut a word in half
            cur = f"{tail} {u}" if tail else u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur:
        out.append(cur)
    return [c[: 2 * size] for c in out]


@lru_cache(maxsize=1)
def embedder():
    """loads the embedding model (offline if its already downloaded)"""
    from huggingface_hub import try_to_load_from_cache

    if try_to_load_from_cache(EMBED_MODEL, "config.json"):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts: list[str]) -> list[list[float]]:
    """turns texts into vectors"""
    return embedder().encode(texts, batch_size=64, normalize_embeddings=True).tolist()


# two collections: general stuff (SWPC, DONKI) and our own project reports.
# the project one only gets searched for questions about our models (see route.py)
REFERENCE, PROJECT = "aurora_reference", "aurora_project"
SWPC_SOURCES = ["swpc_scales", "swpc_glossary", "swpc_discussion", "swpc_3day", "swpc_alerts"]


def collection_for(source: str) -> str:
    """which collection a document goes in"""
    return PROJECT if source == "project" else REFERENCE


@lru_cache(maxsize=4)
def collection(name: str = REFERENCE):
    """opens (or creates) a chroma collection"""
    import chromadb

    client = chromadb.PersistentClient(path=str(DB))
    return client.get_or_create_collection(name, embedding_function=None,
                                           metadata={"hnsw:space": "cosine"})  # fmt: skip


def build() -> dict[str, int]:
    """rebuilds both collections from scratch. returns how many chunks went in each"""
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
    for name in (REFERENCE, PROJECT, "aurora_corpus"):  # aurora_corpus = old version, delete it too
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
    """top k chunks for a query from one collection (can limit it to some sources)"""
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
