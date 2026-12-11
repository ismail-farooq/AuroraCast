"""packs the chatbot for the vercel site: the in-browser search (transformers.js) and the
serverless chat function (web/api/chat.py).

writes
- web/public/rag/index.json + emb.bin: chunk ids, sources and int8 embeddings, plus the
  routing rules from route.browser_config(). the browser embeds the question with the
  same model (onnx copy of all-MiniLM-L6-v2) and picks the chunks
- web/api/_vendor/: chunks.json (chunk text by id) and copies of the python modules the
  function runs (rag chat/tools/route/index, aurora.boundary, api schemas). copies only,
  made by this script, so there is still one implementation

all of it is gitignored; rerun after `python -m rag.index`:
    python -m rag.export_web
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from rag import index, route

ROOT = index.ROOT
WEB_INDEX = ROOT / "web" / "public" / "rag"
VENDOR = ROOT / "web" / "api" / "_vendor"
BROWSER_MODEL = "Xenova/all-MiniLM-L6-v2"  # onnx copy of index.EMBED_MODEL for transformers.js
COPIES = {
    "rag/__init__.py": "rag/__init__.py",
    "rag/chat.py": "rag/chat.py",
    "rag/tools.py": "rag/tools.py",
    "rag/route.py": "rag/route.py",
    "rag/index.py": "rag/index.py",
    "src/aurora/__init__.py": "aurora/__init__.py",
    "src/aurora/boundary.py": "aurora/boundary.py",
    "api/schemas.py": "chat_schemas.py",
}


def quantize(emb: np.ndarray) -> tuple[np.ndarray, float]:
    """float embeddings -> int8 with one shared scale (value = int8 / scale)"""
    scale = 127.0 / float(np.abs(emb).max())
    return np.clip(np.round(emb * scale), -127, 127).astype(np.int8), scale


def export(web_index: Path = WEB_INDEX, vendor: Path = VENDOR) -> dict:
    """writes the browser index and the function's files; returns counts and sizes"""
    ids, coll, src, embs, chunks = [], [], [], [], {}
    for c_i, name in enumerate((index.REFERENCE, index.PROJECT)):
        r = index.collection(name).get(include=["embeddings", "documents", "metadatas"])
        for i, e, d, m in zip(r["ids"], r["embeddings"], r["documents"], r["metadatas"],
                              strict=True):  # fmt: skip
            ids.append(i)
            coll.append(c_i)
            src.append(m["source"])
            embs.append(e)
            chunks[i] = [m["title"], m["url"], m["source"], d]
    if not ids:
        raise FileNotFoundError(f"no chunks in {index.DB}: run python -m rag.index first")
    q, scale = quantize(np.asarray(embs, dtype=np.float32))
    sources = sorted(set(src))
    meta = {
        "model": BROWSER_MODEL,
        "dim": int(q.shape[1]),
        "scale": scale,
        "collections": [index.REFERENCE, index.PROJECT],
        "sources": sources,
        "ids": ids,
        "collection": coll,
        "source": [sources.index(s) for s in src],
        "config": route.browser_config(),
    }
    web_index.mkdir(parents=True, exist_ok=True)
    (web_index / "index.json").write_text(json.dumps(meta, separators=(",", ":")), "utf-8")
    (web_index / "emb.bin").write_bytes(q.tobytes())
    if vendor.exists():
        shutil.rmtree(vendor)
    for a, b in COPIES.items():
        (vendor / b).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / a, vendor / b)
    (vendor / "chunks.json").write_text(json.dumps(chunks, separators=(",", ":")), "utf-8")
    return {"chunks": len(ids), "emb_mb": round(q.nbytes / 1e6, 1),
            "index_mb": round((web_index / "index.json").stat().st_size / 1e6, 1),
            "text_mb": round((vendor / "chunks.json").stat().st_size / 1e6, 1)}  # fmt: skip


if __name__ == "__main__":
    print(export())
