"""the chatbot on the vercel site (a python serverless function, FastAPI).

the browser does the search itself (transformers.js, see src/lib/browserRag.ts) and sends
the ids of the chunks it picked. this function looks their text up, runs the same chat
loop as the local API (rag.chat.answer) on Groq, and answers. the forecast tools read the
small chat_snapshot.json the github action publishes next to the other forecast files.

the python modules come from api/_vendor/, copied there by `python -m rag.export_web`.
needs GROQ_API_KEY (and VITE_DATA_URL or AURORA_DATA_URL) in the vercel project settings.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_vendor"))

from chat_schemas import BrowserChatRequest, ChatResponse  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402

from rag import chat as C  # noqa: E402

SNAPSHOT_TTL_S = 60
PER_MINUTE, PER_DAY = 6, 60  # per visitor and per running instance, a soft limit only

app = FastAPI(title="AuroraCast chat", docs_url=None, redoc_url=None, openapi_url=None)
_snap: dict = {"t": 0.0, "data": None}
_calls: dict[str, deque] = defaultdict(deque)


@lru_cache(maxsize=1)
def chunks() -> dict[str, list[str]]:
    """chunk id -> [title, url, source, text], from rag.export_web"""
    return json.loads((HERE / "_vendor" / "chunks.json").read_text("utf-8"))


def hits_for(ids: list[str]) -> list[dict]:
    """the chunks the browser picked, in its order, with their text (unknown ids skipped)"""
    out, table = [], chunks()
    for i in dict.fromkeys(ids):
        if i in table:
            title, url, source, text = table[i]
            out.append({"id": i, "title": title, "url": url, "source": source, "text": text})
    return out[: C.K_CHUNKS]


def snapshot() -> dict:
    """latest chat_snapshot.json, cached for a minute. {} if it cant be fetched (the tools
    then report an error to the model instead of making numbers up)"""
    base = (os.environ.get("AURORA_DATA_URL") or os.environ.get("VITE_DATA_URL") or "").rstrip("/")
    if not base:
        return {}
    if _snap["data"] is None or time.time() - _snap["t"] > SNAPSHOT_TTL_S:
        try:
            url = f"{base}/chat_snapshot.json?m={int(time.time() // 60)}"
            with urllib.request.urlopen(url, timeout=8) as r:
                _snap["data"] = json.loads(r.read().decode("utf-8"))
            _snap["t"] = time.time()
        except Exception:
            return _snap["data"] or {}
    return _snap["data"]


def check_rate(ip: str) -> None:
    """refuses a visitor who sends too many messages (memory of this instance only)"""
    now = time.time()
    q = _calls[ip]
    while q and now - q[0] > 86400:
        q.popleft()
    if len(q) >= PER_DAY or sum(now - t < 60 for t in q) >= PER_MINUTE:
        raise HTTPException(429, "Too many messages, please wait a minute and try again.")
    q.append(now)


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: BrowserChatRequest, request: Request) -> ChatResponse:
    """one chat turn"""
    ip = (request.headers.get("x-forwarded-for") or "?").split(",")[0].strip()
    check_rate(ip)
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "The chatbot is not set up on this site (no GROQ_API_KEY).")
    from groq import Groq

    hits = hits_for(req.chunk_ids)
    try:
        r = C.answer(req.message, [h.model_dump() for h in req.history],
                     client=Groq(api_key=key), snap=snapshot(),
                     search=lambda q, k: hits)  # fmt: skip
    except Exception as exc:
        err = C.http_error(exc)
        if err is None:
            raise
        raise HTTPException(*err) from exc
    return ChatResponse(answer=r.answer, citations=r.citations, tool_calls=r.tool_calls,
                        model=r.model)  # fmt: skip
